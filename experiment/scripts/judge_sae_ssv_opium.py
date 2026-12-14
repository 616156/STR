"""Use the exact saved OPIUM judge implementation on the new output root."""
from sae_ssv_opium import OUT
import opium_judge
opium_judge.OUT=OUT
if __name__=='__main__':opium_judge.main()
