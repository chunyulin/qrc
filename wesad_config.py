"""
wesad_config.py
===============
Shared configuration, sensor layout, QuantumReservoir class,
and reservoir builders.  Imported by both:
  - wesad_preprocess.py  (slow, run once)
  - wesad_train.py       (fast, run many times)
"""

import numpy as np

# ─────────────────────────────────────────────
# WINDOWING DEFAULTS
# ─────────────────────────────────────────────

WINDOW_SEC   = 60    # window length in seconds
OVERLAP_SEC  = 0     # overlap in seconds  (0 = non-overlapping)
LABEL_FS     = 700   # WESAD label stream sampling rate (Hz)
WASHOUT_FRAC = 0.05  # fraction of window used as reservoir washout

# ─────────────────────────────────────────────
# LABEL MAPPING
# ─────────────────────────────────────────────

LABEL_MAP    = {1: 0, 2: 1, 3: 2}   # baseline→0, stress→1, amusement→2
VALID_LABELS = set(LABEL_MAP.keys())
CLASS_NAMES  = ["Baseline", "Stress", "Amusement"]

# ─────────────────────────────────────────────
# SENSOR GROUPS
# key: (signal_key_in_subject_dict, sampling_rate_Hz, n_reservoir_nodes)
# ─────────────────────────────────────────────

SENSOR_GROUPS = {
    "wrist_bvp":  ("wrist_bvp",   64,  80, 0.4),
    "wrist_eda":  ("wrist_eda",    4,  40, 0.3),
    "wrist_temp": ("wrist_temp",   4,  40, 0.3),
    "wrist_acc":  ("wrist_acc",   32,  60, 0.35),
    "chest_ecg":  ("chest_ecg",  700, 100, 0.5),
    "chest_eda":  ("chest_eda",  700,  80, 0.5),
    "chest_emg":  ("chest_emg",  700,  80, 0.5),
    "chest_resp": ("chest_resp", 700,  80, 0.5),
    "chest_temp": ("chest_temp", 700,  60, 0.5),
    "chest_acc":  ("chest_acc",  700,  80, 0.5),
}

FUSION_RESERVOIR_SIZE = 200

# ─────────────────────────────────────────────
# BASELINE NORMALISATION SETTINGS
# ─────────────────────────────────────────────

BASELINE_LABEL   = 1      # WESAD label value for baseline condition
BASELINE_TRIM    = 0.10   # trim 10 % each end of baseline → use middle 80 %
RANGE_NORM_KEYS  = {"wrist_temp", "chest_temp"}   # use range not std (slow drift)

# ─────────────────────────────────────────────
# QUANTUM RESERVOIR
# ─────────────────────────────────────────────

class QuantumReservoir:
    """
    Feedback Quantum Reservoir (FQR).

    Quantum-inspired features:
      - Orthogonal (Haar-random QR) recurrent weight matrix W  (unitary-like)
      - Phase encoding: u_i  →  [cos(π·u_i),  sin(π·u_i)]
      - Separate feedback weight matrix W_fb (second recurrent loop)
      - Leaky-integrator update with echo-state property

    Dynamics (per time-step t):
        pre   = W_in @ phase_encode(u[t])  +  W @ x[t-1]  +  W_fb @ x[t-1]
        x[t]  = (1 - leak) * x[t-1]  +  leak * tanh(pre)
    """

    def __init__(self,
                 n_reservoir,
                 spectral_radius,
                 input_scaling,
                 feedback_scaling,
                 leak_rate,
                 sparsity,
                 seed):
        self.N       = n_reservoir
        self.sr      = spectral_radius
        self.in_sc   = input_scaling
        self.fb_sc   = feedback_scaling
        self.leak    = leak_rate
        self.sparsity = sparsity
        self.rng     = np.random.default_rng(seed)
        self._W      = None
        self._W_in   = None
        self._W_fb   = None

    # ── weight initialisation (lazy, on first call) ──────────────────────────

    def _build_weights(self, n_input):
        N, rng = self.N, self.rng

        # Sparse recurrent W, then orthogonalise via QR
        W = rng.standard_normal((N, N))
        W[rng.random((N, N)) < self.sparsity] = 0.0
        Q, _ = np.linalg.qr(W)
        eig  = np.max(np.abs(np.linalg.eigvals(Q)))
        self._W = Q * (self.sr / eig) if eig > 1e-8 else Q

        # Input weights operate on phase-encoded input (dim = 2 × n_input)
        self._W_in = (rng.random((N, 2 * n_input)) - 0.5) * 2 * self.in_sc
        # Feedback weights
        #self._W_fb = (rng.random((N, N)) - 0.5) * 2 * self.fb_sc

    # ── phase encoding ───────────────────────────────────────────────────────

    @staticmethod
    def _phase_encode(u):       
        """Map each feature to [cos(π·u), sin(π·u)]; u clipped to [-1, 1]."""
        pu = np.pi * np.clip(u, -1.0, 1.0)
        return np.concatenate([np.cos(pu), np.sin(pu)])

    # ── forward pass ─────────────────────────────────────────────────────────

    def run(self, U, washout=50):
        """
        Drive the reservoir with input sequence U.
        U       : ndarray (T, n_input)
        washout : int   — steps to discard at start (transient)

        Returns states : ndarray (T - washout, N)
        """
        T, n_input = U.shape   ## (win*fs, channels:[1,3] )
        if self._W is None:
            self._build_weights(n_input)

        x      = np.zeros(self.N)
        states = []

        for t in range(T):
            #pre = ( self._W_in @ self._phase_encode(U[t])   +   self._W @ x  +   self._W_fb @ x  )  # dim: (N,)            
            pre = ( self._W_in @ self._phase_encode(U[t])   +   self._W @ x )            
            x = (1 - self.leak) * x + self.leak * np.tanh(pre)
            if t >= washout:
                states.append(x.copy())

        return np.array(states) if states else np.zeros((0, self.N))   ##  ( #points that not washed, res_N )

    def run_window_summary(self, U, washout=50):
        """
        Summerize all reservior middle state in a window ( [mean, std, min, max] ).
        Output shape: (4 * N,)
        """
        washout = min(washout, max(0, len(U) - 1))
        states  = self.run(U, washout=washout)
        if len(states) == 0:
            return np.zeros(4 * self.N)

        return np.concatenate([ states.mean(0), states.std(0), states.min(0),  states.max(0) ])


# RESERVOIR BUILDERS
# ─────────────────────────────────────────────

def build_sub_reservoirs(seed=0):
    """Dict of QuantumReservoir per sensor."""
    return {
        name: QuantumReservoir(
            n_reservoir      = n_res,
            spectral_radius  = 0.95,
            input_scaling    = 0.5,
            feedback_scaling = 0.3,
            leak_rate        = alpha,  
            sparsity         = 0.8,
            seed             = seed + i,   ### each channel has different QR weight
        )
        for i, (name, (_, _, n_res, alpha)) in enumerate(SENSOR_GROUPS.items())
    }


def build_fusion_reservoir(seed=99):
    return QuantumReservoir(
        n_reservoir      = FUSION_RESERVOIR_SIZE,
        spectral_radius  = 0.90,
        input_scaling    = 0.4,
        feedback_scaling = 0.2,
        leak_rate        = 0.20,
        sparsity         = 0.70,
        seed             = seed,
    )
