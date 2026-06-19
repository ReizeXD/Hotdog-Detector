from fastapi import APIRouter, File, UploadFile
from services.classifier_service import classifier_bytes

router = APIRouter()

@router.post("/analisar")
async def analisar_imagem(file: UploadFile = File(...)):
    # Lê os bytes da imagem enviada pelo navegador
    contents = await file.read()
    
    # Delega a matemática pesada para a camada de serviço
    eh_hotdog = classifier_bytes(contents)
    
    # Retorna a resposta HTTP
    return {"is_hotdog": eh_hotdog}