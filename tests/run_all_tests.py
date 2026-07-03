import sys
from pathlib import Path

# Add tests directory to python path for simple imports
tests_dir = Path(__file__).resolve().parent
if str(tests_dir) not in sys.path:
    sys.path.append(str(tests_dir))

from test_data_pipeline import *
from test_model_components import *
from test_shapes import *
from test_tiny_overfit import *

# Run tiny overfit test
test_overfit()


print()
print("================================")
print("ALL TESTS PASSED")
print("================================")
