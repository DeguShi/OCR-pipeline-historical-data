"""X04 Colab launcher (free T4), run on the VM with `colab exec -s x04 -f records/colab_jobs/x04_launch.py`. Before it,
upload /content/code.tgz (`git archive HEAD`), /content/x04_sha.txt and /content/x04_job.txt holding
"MODE VARIANT" (MODE smoke | full; VARIANT raw | blue_illum | illum). Idempotent: never relaunches a running job."""
import subprocess
import tarfile
from pathlib import Path

MODE, VARIANT = Path('/content/x04_job.txt').read_text().split()
W = Path('/content/x04')
LOG = W / f'outputs/job_{MODE}_{VARIANT}.log'
if LOG.exists() and 'JOB_' not in LOG.read_text(errors='replace'):
    print(f'x04 {MODE} {VARIANT} already running, not relaunched')
    raise SystemExit(0)
if not (W / 'tools/run_x04.sh').exists():
    W.mkdir(exist_ok=True)
    tarfile.open('/content/code.tgz').extractall(W, filter='data')
SHA = Path('/content/x04_sha.txt').read_text().strip()
JOB = r'''#!/bin/bash
set -euo pipefail
cd /content/x04
SECONDS=0
if [ ! -f /content/setup_done ]; then
  (command -v /usr/bin/time >/dev/null || (apt-get -qq update && apt-get -qq install -y time)) >/dev/null 2>&1
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON bash -c '(command -v uv || pip install -q uv) >/dev/null && uv venv -q --python 3.12.12 --python-preference only-managed /content/venv && uv pip install -q --python /content/venv/bin/python -r requirements.txt'
  touch /content/setup_done
fi
if [ ! -f /content/train_setup_done ]; then  # the 2026-11-19 smoke died here: ketos' tensorboard logger needs it
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON uv pip install -q --python /content/venv/bin/python -r tools/requirements-train.txt
  touch /content/train_setup_done
fi
echo "PART setup ${SECONDS}s"
export PY=/content/venv/bin/python KETOS=/content/venv/bin/ketos
if [ MODE_HERE = smoke ]; then
  O=outputs/x04_smoke; rm -rf $O; export E20_EPOCHS=1 X04_TUNE=6 X04_SWEEP=0
else
  O=outputs/x04
fi
mkdir -p $O/VAR_HERE; echo SHA_HERE > $O/VAR_HERE/git_sha.txt
sha256sum tools/run_x04.sh tools/run_e20.sh tools/rebuild_training_lines.py configs/x04/VAR_HERE.json tools/export_posteriors.py tools/postcorr_from_posteriors.py tools/p6_sweep.py tools/score_lines.py > $O/VAR_HERE/sha_tools.txt
(uv pip freeze -p /content/venv/bin/python > $O/VAR_HERE/env.txt; nvidia-smi; nproc; free -g; hostname) > $O/VAR_HERE/machine.txt 2>&1 || true
for part in train tune; do
  SECONDS=0; /usr/bin/time -v bash tools/run_x04.sh $part VAR_HERE $O cuda:0 2> $O/VAR_HERE/time_$part.txt; echo "PART $part ${SECONDS}s"
  grep -E 'Elapsed|Maximum resident' $O/VAR_HERE/time_$part.txt | sed "s/^/  $part /"
done
'''.replace('MODE_HERE', MODE).replace('VAR_HERE', VARIANT).replace('SHA_HERE', SHA)
open(f'/content/x04_{MODE}_{VARIANT}.sh', 'w').write(JOB)
(W / 'outputs').mkdir(exist_ok=True)
subprocess.Popen(['bash', '-c', f'(bash /content/x04_{MODE}_{VARIANT}.sh && echo JOB_OK || echo JOB_FAILED) > {LOG} 2>&1'],
                 start_new_session=True, cwd=str(W))
print(f'x04 {MODE} {VARIANT} job started')
