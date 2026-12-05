import json, os, pathlib, subprocess, sys

USE_HW = os.environ.get("USE_HW", "0") == "1"
_RESULT_PREFIX = "QCOM_ORACLE_RESULT="
_ROOT = pathlib.Path(__file__).parents[3]


def run_probe(device, probe):
  env = os.environ.copy()
  env.update(DEV=device, CACHELEVEL="0")
  if device.startswith("NULL"): env["NULL_ALLOW_COPYOUT"] = "1"
  proc = subprocess.run((sys.executable, "-m", "test.qcom.hw.runner", probe), env=env, text=True,
                        cwd=_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
  if proc.returncode:
    raise RuntimeError(f"QCOM oracle failed on {device}:\n{proc.stdout}")
  result = next((line.removeprefix(_RESULT_PREFIX) for line in proc.stdout.splitlines() if line.startswith(_RESULT_PREFIX)), None)
  if result is None: raise RuntimeError(f"QCOM oracle returned no result on {device}:\n{proc.stdout}")
  return json.loads(result)


def run_oracle(probe):
  mock = run_probe("MOCK+QCOM:IR3", probe)
  if mock["gpu_id"] != [6, 3, 0]: raise RuntimeError(f"MockGPU oracle requires A630 state, got {mock['gpu_id']}")
  if mock["pm4_mergedregs"] != [image["mergedregs"] for image in mock["images"]]:
    raise AssertionError("Mesa register mode does not match the MockGPU PM4 register mode")
  if mock["pm4_local_size"] != [image["local_size"] for image in mock["images"]]:
    raise AssertionError("Mesa local size does not match the MockGPU PM4 local size")
  if mock["pm4_constant_demotion"] != [True]:
    raise AssertionError("MockGPU PM4 did not enable NIR constant demotion")
  if not USE_HW: return mock
  hardware = run_probe("QCOM:IR3", probe)
  if hardware["gpu_id"] != [6, 3, 0]: raise RuntimeError(f"QCOM oracle requires A630, got {hardware['gpu_id']}")
  if mock["images"] != hardware["images"]: raise AssertionError("MockGPU and A630 executed different IR3 images")
  if mock["inputs"] != hardware["inputs"]: raise AssertionError("MockGPU and A630 received different input bits")
  if mock["output"] != hardware["output"]:
    raise AssertionError(f"MockGPU output {mock['output']} != A630 output {hardware['output']}")
  return hardware
