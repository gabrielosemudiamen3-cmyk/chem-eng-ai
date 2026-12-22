"""
pretrained_image_video.py - real-quality text-to-image and text-to-video
using open models (the practical way, since training these needs huge GPUs).

Setup:
    pip install torch diffusers transformers accelerate sentencepiece imageio imageio-ffmpeg
Run:
    python pretrained_image_video.py image "a futuristic city at sunset"
    python pretrained_image_video.py video "a cat walking in the rain"

Needs an NVIDIA GPU (8GB+ for images, 12GB+ for video) or Google Colab.
"""
import sys
import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "image"
prompt = sys.argv[2] if len(sys.argv) > 2 else "a beautiful mountain lake at sunrise"

if mode == "image":
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to("cuda")
    img = pipe(prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
    img.save("output.png")
    print("saved output.png")
else:
    from diffusers import CogVideoXPipeline
    from diffusers.utils import export_to_video
    pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()      # saves GPU memory
    pipe.vae.enable_tiling()
    frames = pipe(prompt, num_frames=49, num_inference_steps=30, guidance_scale=6).frames[0]
    export_to_video(frames, "output.mp4", fps=8)
    print("saved output.mp4")