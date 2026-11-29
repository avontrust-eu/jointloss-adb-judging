import json,unittest
from pathlib import Path
import numpy as np
from quantassess.benchmark import model,SCENARIOS
class Table5Tests(unittest.TestCase):
 def test_rounding_agreement(self):
  table=json.loads((Path(__file__).resolve().parents[1]/'config/table5_reference.json').read_text())
  for scenario in SCENARIOS:
   _,p,F=model(scenario);delta=abs(p@F-np.array(table['values'][scenario]))
   self.assertTrue(np.all(delta<=np.array(table['rounding_half_units'])+1e-10),(scenario,delta))
if __name__=='__main__':unittest.main()
