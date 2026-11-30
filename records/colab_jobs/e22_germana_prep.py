"""E22 GERMANA prep on a fresh Colab VM, run with `colab exec -s SESSION -f records/colab_jobs/e22_germana_prep.py` after
/content/code.tgz (`git archive HEAD`), /content/e22_sha.txt and /content/e22_job.txt are uploaded, and before
records/colab_jobs/e22_launch.py. Runs in the background and writes /content/gm2_prep.log ending in PREP_OK or PREP_FAILED:
  1. the GERMANA archive (README amendment 4: public, CC BY-NC 3.0, evaluation only), sha256-checked, in its own directory;
  2. the code bundle into /content/e22;
  3. the three Spanish dictionary files from the HF repo, sha256-checked by setup_pipeline.fetch.
Used for GERMANA runs 2 and 3 (2026-11-29/30)."""
import subprocess

CMD = r'''set -euo pipefail
mkdir -p /content/germana_dl /content/e22
cd /content/germana_dl
[ -f germana.tar.gz ] || curl -sSL --retry 3 -o germana.tar.gz https://mldata-static.ml.tu-berlin.de/repository/data/download/germana/index.html
echo "da23b332fa9bc5da09516a134bcd0d12e7c90034f42149b34decb93888c0bf49  germana.tar.gz" | sha256sum -c -
tar xzf /content/code.tgz -C /content/e22
cd /content/e22
python3 -I -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
import setup_pipeline as s
for p in ('es_hist_gutenberg_w1.txt', 'es_hist_gutenberg_w1.ngrams.npz', 'es_hist_gutenberg_catmus8.ngrams.npz'):
    path = Path('models/lexicon') / p
    s.fetch(path, *s.DOWNLOADS[path]); print('DICT_OK', path)
"
sha256sum records/colab_jobs/e22_launch.py tools/e22_prepare_germana.py tools/run_e22.sh tools/e22_by_language.py
cat /content/e22_sha.txt /content/e22_job.txt
'''
open('/content/gm2_prep.sh', 'w').write(CMD)
subprocess.Popen(['bash', '-c', '(bash /content/gm2_prep.sh && echo PREP_OK || echo PREP_FAILED) > /content/gm2_prep.log 2>&1'],
                 start_new_session=True)
print('prep started')
