from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from typing import List

app = FastAPI(title="Pharma Solubility API")

# --- ENABLE CORS (Required for Flutter Web/Mobile) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD MODELS GLOBALLY ---
# Loading these outside the endpoint makes the response time much faster
with open('solubility_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# --- CHEMISTRY HELPER ---
def get_mol_type_and_pka(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return 7.0, 'neutral'
    has_acid = mol.HasSubstructMatch(Chem.MolFromSmarts('[C,S](=[O])O'))
    has_base = mol.HasSubstructMatch(Chem.MolFromSmarts('[NX3;H2,H1,H0]'))
    if has_acid: return 4.5, 'acid'
    if has_base: return 9.0, 'base'
    return 7.0, 'neutral'

# --- DATA MODELS ---
class PredictRequest(BaseModel):
    smiles: str
    ph: float = 7.4

class BulkRequest(BaseModel):
    smiles: str

# --- ENDPOINTS ---

@app.get("/")
def health_check():
    return {"status": "online", "model": "XGBoost-2048bit"}

@app.post("/predict")
async def predict_single(data: PredictRequest):
    """Predicts solubility for a single specific pH."""
    mol = Chem.MolFromSmiles(data.smiles)
    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES string")
    
    pka_est, m_type = get_mol_type_and_pka(data.smiles)
    fp = list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    meta = [Descriptors.MolLogP(mol), Descriptors.MolWt(mol), Descriptors.TPSA(mol), 
            mol.GetNumHeavyAtoms(), Descriptors.NumHAcceptors(mol), 
            Descriptors.NumHDonors(mol), data.ph, pka_est]
    
    X = scaler.transform(np.array(fp + meta).reshape(1, -1))
    prediction = model.predict(X)[0]
    
    return {
        "smiles": data.smiles,
        "ph": data.ph,
        "logS": float(round(prediction, 4)),
        "mol_type": m_type,
        "pka_predicted": pka_est
    }

@app.post("/bulk-predict")
async def predict_bulk(data: BulkRequest):
    """Returns 28 points for Flutter graph plotting (pH 0 to 14)."""
    mol = Chem.MolFromSmiles(data.smiles)
    if not mol:
        raise HTTPException(status_code=400, detail="Invalid SMILES string")
    
    pka_est, m_type = get_mol_type_and_pka(data.smiles)
    
    # Pre-calculate constants to save CPU time
    fp = list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    logp, mw, tpsa = Descriptors.MolLogP(mol), Descriptors.MolWt(mol), Descriptors.TPSA(mol)
    ha, hacc, hdon = mol.GetNumHeavyAtoms(), Descriptors.NumHAcceptors(mol), Descriptors.NumHDonors(mol)
    
    ph_range = np.linspace(0, 14, 28) 
    bulk_input = []
    for ph in ph_range:
        meta = [logp, mw, tpsa, ha, hacc, hdon, ph, pka_est]
        bulk_input.append(fp + meta)
        
    X_scaled = scaler.transform(np.array(bulk_input))
    preds = model.predict(X_scaled)
    
    return {
        "smiles": data.smiles,
        "phs": ph_range.tolist(),
        "solubilities": preds.tolist(),
        "mol_type": m_type
    }