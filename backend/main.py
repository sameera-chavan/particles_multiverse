import base64
import io
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np

from model import get_model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LATENT_DIM = 16
generator = get_model(latent_dim=LATENT_DIM)

# Create a fixed projection from 3D to 16D so the universe remains consistent
# across all connections until restart.
torch.manual_seed(42)
GLOBAL_PROJECTION = torch.randn(3, LATENT_DIM)
GLOBAL_OFFSET = torch.randn(1, LATENT_DIM) * 2.0

def get_base64_image(z_tensor):
    with torch.no_grad():
        out = generator(z_tensor)
    
    # Process output image (1, 3, 128, 128) [-1, 1] -> [0, 255]
    img_tensor = out.squeeze(0).cpu()
    img_tensor = (img_tensor + 1.0) / 2.0  # scale to [0, 1]
    img_tensor = torch.clamp(img_tensor, 0, 1)
    
    img_array = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    image = Image.fromarray(img_array)
    
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_json()
            x = float(data.get("x", 0))
            y = float(data.get("y", 0))
            z = float(data.get("z", 0))
            scale = float(data.get("latent_scale", 1.0)) 
            
            # Create a 3D vector
            pos = torch.tensor([[x, y, z]]) * scale
            
            # Project to latent space and add offset
            z_latent = torch.mm(pos, GLOBAL_PROJECTION) + GLOBAL_OFFSET
            
            img_b64 = get_base64_image(z_latent)
            
            await websocket.send_json({
                "image": "data:image/jpeg;base64," + img_b64,
                "latent_coords": z_latent[0].tolist()[:4] # send a sample for UI
            })
            
    except WebSocketDisconnect:
        pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
