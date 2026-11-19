"""E21 Colab launcher, run on the VM with `colab exec -s e21 -f records/colab_jobs/e21_launch.py`. Before it, upload
/content/code.tgz (`git archive HEAD`), /content/book.tgz (the E19 run-2 book dir: images/, references/,
manifest.json), /content/e21_sha.txt and /content/e21_mode.txt (smoke | full). Idempotent: never relaunches a
running job of the same mode. Free Colab CPU VM."""
import subprocess
import tarfile
from pathlib import Path

MODE = Path('/content/e21_mode.txt').read_text().strip()
W = Path('/content/e21')
LOG = W / f'outputs/job_{MODE}.log'
if LOG.exists() and 'JOB_' not in LOG.read_text(errors='replace'):
    print(f'e21 {MODE} already running, not relaunched')
    raise SystemExit(0)
if not (W / 'tools/run_e21.sh').exists():
    W.mkdir(exist_ok=True)
    tarfile.open('/content/code.tgz').extractall(W, filter='data')
    (W / 'data/e21').mkdir(parents=True, exist_ok=True)
    tarfile.open('/content/book.tgz').extractall(W / 'data/e21', filter='data')
SHA = Path('/content/e21_sha.txt').read_text().strip()
JOB = r'''#!/bin/bash
set -euo pipefail
cd /content/e21
SECONDS=0
if [ ! -f /content/setup_done ]; then
  (command -v /usr/bin/time >/dev/null || (apt-get -qq update && apt-get -qq install -y time)) >/dev/null 2>&1
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON bash -c '(command -v uv || pip install -q uv) >/dev/null && uv venv -q --python 3.12.12 --python-preference only-managed /content/venv && uv pip install -q --python /content/venv/bin/python -r requirements.txt && uv venv -q --python 3.12.12 --python-preference only-managed /content/dvenv && uv pip install -q --python /content/dvenv/bin/python -r tools/requirements-decoders.txt'
  mkdir -p outputs/lm; H=https://huggingface.co/KobayashiShiroe/OCR-pipeline-historical-data/resolve/main/lm
  for f in kn3_w1.bin kn3_w4b8.bin period_w1.txt period_w4_livro78.txt; do curl -sfL -o outputs/lm/$f $H/$f; done
  cat > /content/lm.sha <<EOF
81cf1f5366ff8354e93b336207fc2bf8f213e5c96bd9d529ef29e93136b7777e  outputs/lm/period_w1.txt
9f87ee1bdc32c4c127d72e4dc9292ba19bca653dc5e3715921a059a96c79a125  outputs/lm/period_w4_livro78.txt
7612318f361a387b9df26354008f744fcd2b5b441732d271160138085a913959  outputs/lm/kn3_w1.bin
782260bbcec940dfb5193cc97b76dbd9686ed3f76c51d6d0b329d7b19c8b080b  outputs/lm/kn3_w4b8.bin
EOF
  sha256sum -c /content/lm.sha
  touch /content/setup_done
fi
echo "PART setup ${SECONDS}s"
export PY=/content/venv/bin/python DPY=/content/dvenv/bin/python
BOOK=data/e21/book
if [ MODE_HERE = smoke ]; then
  O=outputs/e21_smoke; rm -rf $O; export E21_PAGES=3 E21_RECS="r1_st_c1m r4_traprinq" E21_DECODERS="p0 pa p6"
else
  O=outputs/e21
fi
mkdir -p $O; echo SHA_HERE > $O/git_sha.txt
sha256sum /content/book.tgz > $O/book_sha256.txt
sha256sum tools/run_e21.sh tools/e21_report.py tools/export_posteriors.py tools/baseline_pyctcdecode.py tools/postcorr_from_posteriors.py tools/charmap.py tools/score_lines.py > $O/sha_tools.txt
(uv pip freeze -p /content/venv/bin/python > $O/env_pipeline.txt; uv pip freeze -p /content/dvenv/bin/python > $O/env_decoders.txt; nproc; free -g; lscpu | grep 'Model name'; hostname) > $O/machine.txt 2>&1 || true
for part in export decode report; do
  SECONDS=0; /usr/bin/time -v bash tools/run_e21.sh $part $BOOK $O 2> $O/time_$part.txt; echo "PART $part ${SECONDS}s"
  grep -E 'Elapsed|Maximum resident' $O/time_$part.txt | sed "s/^/  $part /"
done
'''.replace('MODE_HERE', MODE).replace('SHA_HERE', SHA)
open(f'/content/e21_{MODE}.sh', 'w').write(JOB)
(W / 'outputs').mkdir(exist_ok=True)
subprocess.Popen(['bash', '-c', f'(bash /content/e21_{MODE}.sh && echo JOB_OK || echo JOB_FAILED) > {LOG} 2>&1'],
                 start_new_session=True, cwd=str(W))
print(f'e21 {MODE} job started', subprocess.run('nproc', capture_output=True, text=True).stdout.strip())
