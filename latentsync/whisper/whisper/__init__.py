"""Local Whisper checkpoint only, no network or shared cache."""
import torch
from .model import ModelDimensions, Whisper

def load_model(name,device):
    checkpoint=torch.load(name,map_location="cpu",weights_only=True)
    model=Whisper(ModelDimensions(**checkpoint["dims"]))
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    return model.eval().to(device)
