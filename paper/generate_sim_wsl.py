# Standalone loader: src/data/__init__ imports torch, which the WSL sim venv lacks.
import importlib.util, sys, time, logging
spec = importlib.util.spec_from_file_location("cv_simulator", "src/data/cv_simulator.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
if sys.argv[1] == "time":
    s = m.CVSimulator()
    for mech in ["E", "EC", "ECE", "DISP1"]:
        t = time.time(); d = s.generate(mech, n_samples=4, seed=0)
        print(mech, d["signals"].shape, round((time.time() - t) / 4, 2), "s/sample", flush=True)
else:
    cfg = {"data": {"cv": {"mechanisms": ["DISP1", "E", "EC", "ECE"], "n_per_class": int(sys.argv[2]),
                           "generation": {"n_workers": int(sys.argv[3])}}}}
    m.generate_dataset(cfg, sys.argv[1], seed=42)
