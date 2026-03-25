import torch
from diffusers import StableDiffusion3Pipeline


def main():
    model_id = "stabilityai/stable-diffusion-3.5-large"

    if torch.cuda.is_available():
        dtype = torch.bfloat16
        device = "cuda"
    elif torch.backends.mps.is_available():
        dtype = torch.bfloat16
        device = "mps"
    else:
        dtype = torch.float16
        device = "cpu"

    print(f"Loading SD 3.5 model from: {model_id}")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )

    print(f"Moving pipeline to device: {device}")
    pipe = pipe.to(device)

    prompt = (
        "normal color retinal fundus photograph, 45 degree field, "
        "centered on optic disc, sharp optic disc margins, homogeneous orange background, "
        "clear and detailed retinal vessels, realistic clinical imaging, high resolution"
    )
    negative_prompt = (
        "text, watermark, logo, low quality, blurry, illustration, painting, cartoon, "
        "3d render, oversaturated colors"
    )
    print("Generating image...")
    images = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=30,
        guidance_scale=5.0,
    ).images

    out_path = "sd35_fundus_test.png"
    images[0].save(out_path)
    print(f"Saved image to {out_path}")


if __name__ == "__main__":
    main()

