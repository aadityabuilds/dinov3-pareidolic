# dinov3-pareidolic

Feed DINOv3 pure random static and it still outputs smooth, repeatable 2D patterns across the image grid. We show that these patterns depend on two positional leaks in its 2D RoPE attention—finite image borders and un-rotated `[CLS]`/register tokens—and that closing both at inference time (without changing a single weight) eliminates the fixed, grid-aligned patterns across DINOv3 sizes and other 2D RoPE Vision Transformers.
