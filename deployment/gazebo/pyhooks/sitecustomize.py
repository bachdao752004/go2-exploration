"""Make every ONNX Runtime session in this Python process single-threaded and non-spinning.

Put this directory first on PYTHONPATH for the sim_reasan nodes only (run.sh does). Their
sessions use ORT defaults: one intra-op thread per physical core that busy-waits between calls.
Measured on an 8-thread laptop, one 50 Hz REASAN policy then burns ~300 % CPU for ~2 % of real
work; nav + filter together took most of the machine and Gazebo slowed to a crawl.
The policies are tiny (MLP + LSTM, batch 1), so one thread costs no latency.
"""
try:
    import onnxruntime as _ort
except ImportError:          # not an ORT process: nothing to patch
    _ort = None

if _ort is not None and not getattr(_ort, "_single_thread_patched", False):
    class _SingleThreadSessionOptions(_ort.SessionOptions):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1
            self.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.add_session_config_entry("session.inter_op.allow_spinning", "0")

    _ort.SessionOptions = _SingleThreadSessionOptions
    _ort._single_thread_patched = True
