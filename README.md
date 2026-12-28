# dinov3-pareidolic

Feed DINOv3 pure random static and it still outputs smooth, repeatable 2D waves across the image grid. We show that these waves come from two positional leaks in its 2D RoPE attention—finite image borders and un-rotated `[CLS]`/register tokens—and that closing both at inference time (without changing a single weight) erases the waves completely across all DINOv3 sizes and other 2D RoPE Vision Transformers.
