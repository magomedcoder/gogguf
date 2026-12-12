// Package mmproj loads CLIP-style mmproj GGUFs (ViT + mm projector) shared by vision-capable models.
package mmproj

import (
	"bytes"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"

	"github.com/magomedcoder/gogguf/pkg/compute"
	"github.com/magomedcoder/gogguf/pkg/exec/dispatch"
	"github.com/magomedcoder/gogguf/pkg/format"
	"github.com/magomedcoder/gogguf/pkg/weights"
)

// Adapter holds a CLIP/mmproj GGUF (ViT + spatial merge + mm projector)
type Adapter struct {
	mapped *format.MappedReader
	store  *weights.Store

	nLayer  int
	embd    int
	ffn     int
	nHead   int
	patch   int
	imgSize int
	projDim int // text embd after merger
	merge   int
	eps     float32
	useGELU bool
	mean    [3]float32
	std     [3]float32
}

// Load opens a CLIP/mmproj GGUF (spatial_merge_size defaults to 2 when absent)
func Load(path string) (*Adapter, error) {
	mr, err := format.OpenFileMapped(path)
	if err != nil {
		return nil, fmt.Errorf("mmproj: %w", err)
	}

	v := &Adapter{mapped: mr, store: weights.New(mr.Reader)}
	if err := v.parseConfig(); err != nil {
		_ = mr.Close()
		return nil, err
	}

	return v, nil
}

func (v *Adapter) parseConfig() error {
	md := v.mapped.Metadata
	meta := format.PrefixedMeta{Prefix: "clip.vision.", MD: md}
	v.nLayer = meta.IntOr("block_count", 0)
	v.embd = meta.IntOr("embedding_length", 0)
	v.ffn = meta.IntOr("feed_forward_length", 0)
	v.nHead = meta.IntOr("attention.head_count", 0)
	v.patch = meta.IntOr("patch_size", 16)
	v.imgSize = meta.IntOr("image_size", 224)
	v.projDim = meta.IntOr("projection_dim", 0)
	v.merge = meta.IntOr("spatial_merge_size", 2)
	v.eps = meta.Float32Or("attention.layer_norm_epsilon", 1e-6)
	if b, err := md.Any("clip.use_gelu"); err == nil {
		if bb, ok := b.(bool); ok {
			v.useGELU = bb
		}
	}
	v.mean = [3]float32{0.5, 0.5, 0.5}
	v.std = [3]float32{0.5, 0.5, 0.5}

	if a, err := md.Any("clip.vision.image_mean"); err == nil {
		if f, ok := a.([]float32); ok && len(f) >= 3 {
			copy(v.mean[:], f[:3])
		}
	}

	if a, err := md.Any("clip.vision.image_std"); err == nil {
		if f, ok := a.([]float32); ok && len(f) >= 3 {
			copy(v.std[:], f[:3])
		}
	}

	if v.nLayer <= 0 || v.embd <= 0 || v.nHead <= 0 || v.projDim <= 0 {
		return fmt.Errorf("mmproj: incomplete clip.vision metadata")
	}

	return nil
}

// Encode runs ViT + spatial merge + mm projector.
func (v *Adapter) Encode(imageBytes []byte) ([][]float32, error) {
	img, _, err := image.Decode(bytes.NewReader(imageBytes))
	if err != nil {
		return nil, fmt.Errorf("mmproj: decode image: %w", err)
	}

	pixels := v.preprocess(img) // [3][H][W] flattened CHW or patch-ready
	patches, grid := v.patchEmbed(pixels)
	nTok := len(patches) / v.embd
	// add position embd
	pos, err := v.store.Floats("v.position_embd.weight")
	if err != nil {
		return nil, err
	}

	for t := 0; t < nTok && t < v.imgSize/v.patch*v.imgSize/v.patch; t++ {
		off := t * v.embd
		for j := 0; j < v.embd; j++ {
			patches[off+j] += pos[off+j]
		}
	}

	x := patches
	for il := 0; il < v.nLayer; il++ {
		x, err = v.visionBlock(il, x, nTok)
		if err != nil {
			return nil, err
		}
	}

	// post LN
	lnW, _ := v.store.Floats("v.post_ln.weight")
	lnB, _ := v.store.Floats("v.post_ln.bias")
	for t := range nTok {
		row := x[t*v.embd : (t+1)*v.embd]
		tmp := make([]float32, v.embd)
		_ = compute.LayerNormInto(tmp, row, lnW, lnB, v.eps)
		copy(row, tmp)
	}

	merged := v.spatialMerge(x, grid)
	nOut := len(merged) / (v.embd * v.merge * v.merge)
	inDim := v.embd * v.merge * v.merge

	// mm.0: inDim -> hidden, GELU; mm.2: hidden -> projDim
	hidden := inDim
	if info, err := v.store.Info("mm.0.weight"); err == nil && len(info.Dimensions) == 2 {
		hidden = int(info.Dimensions[1]) // GGUF dims [in, out]
	}

	out1 := make([]float32, nOut*hidden)
	for t := range nOut {
		in := merged[t*inDim : (t+1)*inDim]
		dst := out1[t*hidden : (t+1)*hidden]
		if err := dispatch.MatMulRawInto(v.store, "mm.0.weight", hidden, inDim, in, dst); err != nil {
			return nil, err
		}

		if b, err := v.store.Floats("mm.0.bias"); err == nil {
			compute.AddBiasInPlace(dst, b)
		}

		if v.useGELU {
			compute.GELUInPlace(dst)
		} else {
			for i := range dst {
				dst[i] = compute.SiLU(dst[i])
			}
		}
	}

	out := make([][]float32, nOut)
	for t := range nOut {
		row := make([]float32, v.projDim)
		if err := dispatch.MatMulRawInto(v.store, "mm.2.weight", v.projDim, hidden, out1[t*hidden:(t+1)*hidden], row); err != nil {
			return nil, err
		}

		if b, err := v.store.Floats("mm.2.bias"); err == nil {
			compute.AddBiasInPlace(row, b)
		}

		out[t] = row
	}

	return out, nil
}

func (v *Adapter) preprocess(img image.Image) []float32 {
	sz := v.imgSize
	out := make([]float32, 3*sz*sz)
	bounds := img.Bounds()
	for y := range sz {
		sy := bounds.Min.Y + y*(bounds.Dy())/sz
		for x := range sz {
			sx := bounds.Min.X + x*(bounds.Dx())/sz
			r, g, b, _ := img.At(sx, sy).RGBA()
			rf := float32(r>>8) / 255
			gf := float32(g>>8) / 255
			bf := float32(b>>8) / 255
			i := y*sz + x
			out[0*sz*sz+i] = (rf - v.mean[0]) / v.std[0]
			out[1*sz*sz+i] = (gf - v.mean[1]) / v.std[1]
			out[2*sz*sz+i] = (bf - v.mean[2]) / v.std[2]
		}
	}

	return out
}

func (v *Adapter) patchEmbed(chw []float32) ([]float32, int) {
	p := v.patch
	sz := v.imgSize
	grid := sz / p
	nTok := grid * grid
	out := make([]float32, nTok*v.embd)
	// Use first patch embed weight; unfold patches and matmul via embedding-style
	// For correctness on micro: gather patch pixels [p*p*3] and project with flattened weight.
	w, err := v.store.Floats("v.patch_embd.weight")
	if err != nil {
		return out, grid
	}

	// weight layout [p][p][3][embd] or ggml [p,p,3,embd]
	bias, _ := v.store.Floats("v.patch_embd.bias")
	for gy := range grid {
		for gx := range grid {
			t := gy*grid + gx
			acc := out[t*v.embd : (t+1)*v.embd]
			for c := range 3 {
				for py := range p {
					for px := range p {
						iy := gy*p + py
						ix := gx*p + px
						pix := chw[c*sz*sz+iy*sz+ix]
						// w index: ((py*p+px)*3+c)*embd + e  - depends on storage
						base := ((py*p+px)*3 + c) * v.embd
						for e := 0; e < v.embd; e++ {
							acc[e] += pix * w[base+e]
						}
					}
				}
			}

			if len(bias) >= v.embd {
				compute.AddBiasInPlace(acc, bias[:v.embd])
			}
		}
	}

	return out, grid
}

func (v *Adapter) visionBlock(il int, x []float32, nTok int) ([]float32, error) {
	p := fmt.Sprintf("v.blk.%d.", il)
	hd := v.embd / v.nHead
	ln1w, _ := v.store.Floats(p + "ln1.weight")
	ln1b, _ := v.store.Floats(p + "ln1.bias")
	normed := make([]float32, len(x))
	for t := range nTok {
		row := x[t*v.embd : (t+1)*v.embd]
		dst := normed[t*v.embd : (t+1)*v.embd]
		_ = compute.LayerNormInto(dst, row, ln1w, ln1b, v.eps)
	}

	// QKV fused (attn_qkv) or separate (attn_q/k/v, standard CLIP); layout per token [q|k|v]
	qkv := make([]float32, nTok*3*v.embd)
	_, errQKV := v.store.Info(p + "attn_qkv.weight")
	for t := range nTok {
		in := normed[t*v.embd : (t+1)*v.embd]
		dst := qkv[t*3*v.embd : (t+1)*3*v.embd]
		if errQKV == nil {
			if err := dispatch.MatMulRawInto(v.store, p+"attn_qkv.weight", 3*v.embd, v.embd, in, dst); err != nil {
				return nil, err
			}

			if b, err := v.store.Floats(p + "attn_qkv.bias"); err == nil {
				compute.AddBiasInPlace(dst, b)
			}

			continue
		}

		for i, n := range []string{"attn_q", "attn_k", "attn_v"} {
			part := dst[i*v.embd : (i+1)*v.embd]
			if err := dispatch.MatMulRawInto(v.store, p+n+".weight", v.embd, v.embd, in, part); err != nil {
				return nil, err
			}

			if b, err := v.store.Floats(p + n + ".bias"); err == nil {
				compute.AddBiasInPlace(part, b)
			}
		}
	}

	attnOut := make([]float32, nTok*v.embd)
	scale := float32(1 / math.Sqrt(float64(hd)))
	for h := 0; h < v.nHead; h++ {
		for tq := range nTok {
			q := qkv[tq*3*v.embd+h*hd : tq*3*v.embd+h*hd+hd]
			scores := make([]float32, nTok)
			maxS := float32(-1e30)
			for tk := range nTok {
				k := qkv[tk*3*v.embd+v.embd+h*hd : tk*3*v.embd+v.embd+h*hd+hd]
				dot := float32(0)

				for i := range hd {
					dot += q[i] * k[i]
				}

				scores[tk] = dot * scale
				if scores[tk] > maxS {
					maxS = scores[tk]
				}
			}
			sum := float32(0)
			for i := range scores {
				scores[i] = float32(math.Exp(float64(scores[i] - maxS)))
				sum += scores[i]
			}

			inv := 1 / sum
			oh := attnOut[tq*v.embd+h*hd : tq*v.embd+h*hd+hd]
			for tk := range nTok {
				w := scores[tk] * inv
				vv := qkv[tk*3*v.embd+2*v.embd+h*hd : tk*3*v.embd+2*v.embd+h*hd+hd]
				for i := range hd {
					oh[i] += w * vv[i]
				}
			}
		}
	}

	proj := make([]float32, nTok*v.embd)
	outName := p + "attn_out"
	if _, err := v.store.Info(outName + ".weight"); err != nil {
		outName = p + "attn_output"
	}

	for t := range nTok {
		if err := dispatch.MatMulRawInto(v.store, outName+".weight", v.embd, v.embd, attnOut[t*v.embd:(t+1)*v.embd], proj[t*v.embd:(t+1)*v.embd]); err != nil {
			return nil, err
		}

		if b, err := v.store.Floats(outName + ".bias"); err == nil {
			compute.AddBiasInPlace(proj[t*v.embd:(t+1)*v.embd], b)
		}

		compute.AddInPlace(proj[t*v.embd:(t+1)*v.embd], x[t*v.embd:(t+1)*v.embd])
	}

	ln2w, _ := v.store.Floats(p + "ln2.weight")
	ln2b, _ := v.store.Floats(p + "ln2.bias")
	ffnIn := make([]float32, v.embd)
	up := make([]float32, v.ffn)
	down := make([]float32, v.embd)
	out := make([]float32, len(proj))
	copy(out, proj)
	for t := range nTok {
		row := proj[t*v.embd : (t+1)*v.embd]
		_ = compute.LayerNormInto(ffnIn, row, ln2w, ln2b, v.eps)
		if err := dispatch.MatMulRawInto(v.store, p+"ffn_up.weight", v.ffn, v.embd, ffnIn, up); err != nil {
			return nil, err
		}

		if b, err := v.store.Floats(p + "ffn_up.bias"); err == nil {
			compute.AddBiasInPlace(up, b)
		}

		if v.useGELU {
			compute.GELUInPlace(up)
		}

		if err := dispatch.MatMulRawInto(v.store, p+"ffn_down.weight", v.embd, v.ffn, up, down); err != nil {
			return nil, err
		}

		if b, err := v.store.Floats(p + "ffn_down.bias"); err == nil {
			compute.AddBiasInPlace(down, b)
		}

		dst := out[t*v.embd : (t+1)*v.embd]
		compute.AddInPlace(dst, down)
	}

	return out, nil
}

func (v *Adapter) spatialMerge(x []float32, grid int) []float32 {
	m := max(v.merge, 1)

	outGrid := grid / m
	inDim := v.embd * m * m
	out := make([]float32, outGrid*outGrid*inDim)
	for oy := range outGrid {
		for ox := range outGrid {
			dst := out[(oy*outGrid+ox)*inDim : (oy*outGrid+ox+1)*inDim]
			o := 0
			for my := 0; my < m; my++ {
				for mx := 0; mx < m; mx++ {
					t := (oy*m+my)*grid + (ox*m + mx)
					copy(dst[o:o+v.embd], x[t*v.embd:(t+1)*v.embd])
					o += v.embd
				}
			}
		}
	}

	return out
}

// ProjDim returns the text embedding width after the merger.
func (v *Adapter) ProjDim() int {
	if v == nil {
		return 0
	}

	return v.projDim
}

// Close releases mmproj resources.
func (v *Adapter) Close() error {
	if v == nil || v.mapped == nil {
		return nil
	}

	return v.mapped.Close()
}
