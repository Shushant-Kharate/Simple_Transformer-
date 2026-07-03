import os
import sys

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules (like types)
sys.path.append(r"C:\root\bin")
sys.path.append(r"C:\root\bin\cppyy")

import ROOT

print("ROOT Version:")
print(ROOT.gROOT.GetVersion())

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Write to ROOT file
f = ROOT.TFile(
    "logs/test.root",
    "RECREATE"
)

tree = ROOT.TTree(
    "test",
    "test tree"
)

from array import array

x = array('f', [0.0])

tree.Branch(
    "x",
    x,
    "x/F"
)

for i in range(10):
    x[0] = float(i)
    tree.Fill()

tree.Write()
f.Close()

print("ROOT write test passed.")

# Read from ROOT file
f = ROOT.TFile(
    "logs/test.root"
)

tree = f.Get("test")
entries = tree.GetEntries()
print(f"Recovered entries: {entries}")

assert entries == 10, f"Expected 10 entries but got {entries}"
f.Close()

print("ROOT read test passed.")
