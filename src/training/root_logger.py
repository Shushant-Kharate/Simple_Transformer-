import os
import sys
from array import array
from pathlib import Path

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

import ROOT

class RootMetricsLogger:
    """
    Logger for training metrics using CERN's ROOT framework.
    Stores epoch, train loss, validation loss, and learning rate in a TTree.
    """
    
    def __init__(self, filepath: str = "logs/metrics.root"):
        """
        Initialize the ROOT logger and create the TTree.
        
        Args:
            filepath: Path to the output ROOT file
        """
        self.filepath = Path(filepath)
        
        # Create parent directories if they don't exist
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Open ROOT file in RECREATE mode
        self.file = ROOT.TFile(str(self.filepath), "RECREATE")
        
        # Create TTree
        self.tree = ROOT.TTree("epoch_metrics", "Training Metrics")
        
        # Define branch buffers using Python array module
        self.epoch = array("i", [0])
        self.train_loss = array("f", [0.0])
        self.val_loss = array("f", [0.0])
        self.lr = array("f", [0.0])
        
        # Create branches
        self.tree.Branch("epoch", self.epoch, "epoch/I")
        self.tree.Branch("train_loss", self.train_loss, "train_loss/F")
        self.tree.Branch("val_loss", self.val_loss, "val_loss/F")
        self.tree.Branch("lr", self.lr, "lr/F")
        
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        lr: float
    ) -> None:
        """
        Log metrics for a single epoch and flush to disk.
        
        Args:
            epoch: Current epoch index
            train_loss: Average training loss for the epoch
            val_loss: Average validation loss for the epoch
            lr: Learning rate for the epoch
        """
        # Fill buffers
        self.epoch[0] = int(epoch)
        self.train_loss[0] = float(train_loss)
        self.val_loss[0] = float(val_loss)
        self.lr[0] = float(lr)
        
        # Fill tree
        self.file.cd()
        self.tree.Fill()
        
        # Write and flush immediately to prevent data loss on crashes
        self.tree.Write("", ROOT.TObject.kOverwrite)
        self.file.Flush()
        
    def close(self) -> None:
        """
        Write the TTree and close the ROOT file.
        """
        if hasattr(self, "file") and self.file:
            self.file.cd()
            self.tree.Write("", ROOT.TObject.kOverwrite)
            self.file.Close()


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("ROOT METRICS LOGGER VERIFICATION")
    print("=" * 60)
    
    # Create logger
    print("\n1. Initializing logger...")
    logger = RootMetricsLogger("logs/metrics.root")
    
    # Write dummy data
    print("2. Logging 10 dummy epochs...")
    for epoch in range(10):
        logger.log_epoch(
            epoch=epoch,
            train_loss=1.0 / (epoch + 1),
            val_loss=1.2 / (epoch + 1),
            lr=3e-4
        )
        
    # Close
    print("3. Closing logger...")
    logger.close()
    print("   Logger closed cleanly.")
    
    # Read file back
    print("\n4. Reading metrics back from file...")
    f = ROOT.TFile("logs/metrics.root")
    tree = f.Get("epoch_metrics")
    
    entries = tree.GetEntries()
    print(f"   Total entries: {entries}")
    assert entries == 10, f"Expected 10 entries, but got {entries}"
    
    print("\n5. Printing first 3 entries:")
    for i, entry in enumerate(tree):
        if i >= 3:
            break
        print(f"   Epoch {entry.epoch}: train_loss={entry.train_loss:.4f}, val_loss={entry.val_loss:.4f}, lr={entry.lr:.6f}")
        
    f.Close()
    
    # Clean up test file
    if os.path.exists("logs/metrics.root"):
        os.remove("logs/metrics.root")
        print("\n6. Cleaned up logs/metrics.root.")
        
    print("\n" + "=" * 60)
    print("ROOT METRICS LOGGER VERIFICATION COMPLETE")
    print("=" * 60)
