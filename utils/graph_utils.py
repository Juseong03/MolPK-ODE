import torch
import numpy as np
from rdkit import Chem

def smiles_to_graph(smiles):
    """
    Convert SMILES string to a simple graph structure.
    Returns:
        nodes: torch.Tensor [num_atoms, num_node_features]
        adj: torch.Tensor [num_atoms, num_atoms]
    """
    if smiles == "POLYMER":
        # Placeholder for mAbs: Single node with special features
        return torch.ones((1, 10)), torch.ones((1, 1))
        
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return torch.zeros((1, 10)), torch.zeros((1, 1))
        
    num_atoms = mol.GetNumAtoms()
    
    # Node features: [Atomic Number, Degree, Hybridization, IsAromatic, TotalNumHs]
    node_feats = []
    for atom in mol.GetAtoms():
        feats = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            int(atom.GetHybridization()),
            int(atom.GetIsAromatic()),
            atom.GetTotalNumHs(),
            atom.GetFormalCharge(),
            atom.GetNumRadicalElectrons(),
            int(atom.GetChiralTag()),
            int(atom.IsInRing()),
            atom.GetMass() * 0.01 # Scaling
        ]
        node_feats.append(feats)
    
    nodes = torch.tensor(node_feats, dtype=torch.float32)
    
    # Adjacency matrix
    adj = torch.zeros((num_atoms, num_atoms), dtype=torch.float32)
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        # Bond type as edge weight
        bt = bond.GetBondTypeAsDouble()
        adj[i, j] = bt
        adj[j, i] = bt
    
    # Add self-loops
    adj += torch.eye(num_atoms)
    
    return nodes, adj

def prepare_drug_graphs():
    from utils.mol_features import DRUG_PROPERTIES
    graphs = {}
    for drug, prop in DRUG_PROPERTIES.items():
        graphs[drug] = smiles_to_graph(prop["SMILES"])
    return graphs
