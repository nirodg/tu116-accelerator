import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
class CompareTest(unittest.TestCase):
    def test_compare_and_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            dirs = [Path(temp)/name for name in ('a', 'b', 'a2')]
            for folder, speed in zip(dirs, (100, 120, 100)):
                folder.mkdir()
                for name in ('source-revision','revision','SHA256SUMS','args.txt','gpu-identity.txt','cpu.txt','kernel.txt','cuda.txt','COMPLETE'):
                    (folder/name).write_text('same')
                for quant in ('Q4_0','Q8_0','BF16'):
                    (folder/f'{quant}.json').write_text(json.dumps([{'backends':'CUDA','n_prompt':0,'n_gen':128,'avg_ts':speed,'stddev_ts':1}]))
            cmd = ['python3',str(ROOT/'scripts/compare.py'), *map(str,dirs)]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn('+20.00%',result.stdout)
            (dirs[1]/'args.txt').write_text('different')
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)

if __name__ == '__main__': unittest.main()
