import hmac
import logging
import os
from fastapi import APIRouter, HTTPException, Request
from api.embedding import process_embedding
from services.database import find_similar_image, insert_image_and_metadata
from typing import Optional

logger = logging.getLogger(__name__)
router = APIRouter()

# Accepted image encodings for /submission (base64 / data URLs only; no remote URLs or text)
ALLOWED_IMAGE_PREFIXES = ("data:image", "/9j/", "R0lGOD")
EMBEDDING_DIM = 768


def require_admin_token(request: Request):
    """Reject the request unless it carries the admin token from ADMIN_TOKEN."""
    expected = os.environ.get("ADMIN_TOKEN")
    provided = request.headers.get("X-Admin-Token", "")
    if not expected or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")

@router.post("/submission")
async def submission(request: Request):
    """
    Process incoming image, get its embedding, 
    find the most similar face in the DB, 
    and return all attributes in the JSON format the frontend expects.
    """
    try:
        data = await request.json()
        
        if 'image' not in data:
            logger.error("Missing 'image' field in request")
            raise HTTPException(status_code=400, detail="Missing 'image' field in request")

        image = data['image']
        if not isinstance(image, str) or not image.startswith(ALLOWED_IMAGE_PREFIXES):
            logger.error("Unsupported 'image' format in request")
            raise HTTPException(status_code=400, detail="'image' must be a base64-encoded image")
        
        # Generate embedding from the image
        user_input_embedding = process_embedding(image)
        if not user_input_embedding:
            logger.error("Failed to generate embedding for the input image")
            raise HTTPException(status_code=400, detail="Failed to process image")
        
        # Find the most similar record
        similar_images = find_similar_image(user_input_embedding, limit=1)
        if not similar_images:
            logger.warning("No similar images found in the database")
            return {"results": []}
        
        most_similar = similar_images[0]
        
        # Log the matchPercent
        logger.info(f"Found similar image with matchPercent: {most_similar['matchPercent']}")
        
        # Round matchPercent
        matchPercent = round(most_similar["matchPercent"], 3)

        # Return the JSON in the shape your frontend wants
        response_json = {
            "image": most_similar["image"],     # or "image_base64" if your DB function returns that key
            "offense": most_similar["offense"],
            "height": most_similar["height"],
            "weight": most_similar["weight"],
            "hairColor": most_similar["hairColor"],
            "eyeColor": most_similar["eyeColor"],
            "race": most_similar["race"],
            "sexOffender": most_similar["sexOffender"],
            "matchPercent": matchPercent
        }

        return response_json

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"An error occurred while processing image: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@router.post("/add-image")
async def add_image(request: Request):
    """
    Endpoint to insert a new image + metadata directly from the frontend.
    This is optional if you prefer the offline 'seed_data.py' approach.
    Requires the X-Admin-Token header to match the ADMIN_TOKEN env var.
    """
    require_admin_token(request)
    try:
        data = await request.json()

        # For storing, we might need a unique filename or row_id
        required_fields = [
            "filename",   # PK
            "image",      # base64
            "embedding",
            "offense",
            "height",
            "weight",
            "hairColor",
            "eyeColor",
            "race",
            "sexOffender"
        ]
        
        # Basic validation
        for field in required_fields:
            if field not in data:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Missing '{field}' in request payload"
                )

        embedding = data["embedding"]
        if (
            not isinstance(embedding, list)
            or len(embedding) != EMBEDDING_DIM
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in embedding)
        ):
            raise HTTPException(
                status_code=400,
                detail=f"'embedding' must be a list of {EMBEDDING_DIM} numbers"
            )
        
        # Insert into DB (filename is PK)
        insert_image_and_metadata(
            filename=data["filename"],
            image_base64=data["image"],
            embedding=data["embedding"],
            sex=data.get("sex", "Unknown"),  # optional
            height=data["height"],
            weight=data["weight"],
            hairColor=data["hairColor"],
            eyeColor=data["eyeColor"],
            race=data["race"],
            sexOffender=bool(data["sexOffender"]),
            offense=data["offense"]
        )
        
        return {"id": data["filename"], "message": "Image + metadata added successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error adding image to database: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to add image")
