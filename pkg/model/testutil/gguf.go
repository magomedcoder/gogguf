package testutil

import (
	"bytes"
	"encoding/binary"

	"github.com/magomedcoder/gogguf/pkg/dtype"
	"github.com/magomedcoder/gogguf/pkg/format"
)

// KV is one GGUF metadata entry (string or fixed-size numeric val)
type KV struct {
	Key string
	Typ format.Type
	Val any
}

// Tensor describes an F32 tensor (GGUF dims, innermost first)
type Tensor struct {
	Name string
	Dims []uint64
}

// BuildGGUF writes a minimal GGUF v3 with F32 tensors; fill supplies each value
func BuildGGUF(meta []KV, tensors []Tensor, fill func(name string, i int) float32) []byte {
	const alignment = 32
	bo := binary.LittleEndian

	var hdr bytes.Buffer
	hdr.WriteString("GGUF")
	_ = binary.Write(&hdr, bo, uint32(3))
	_ = binary.Write(&hdr, bo, uint64(len(tensors)))
	_ = binary.Write(&hdr, bo, uint64(len(meta)))

	writeStr := func(s string) {
		_ = binary.Write(&hdr, bo, uint64(len(s)))
		hdr.WriteString(s)
	}

	for _, e := range meta {
		writeStr(e.Key)
		_ = binary.Write(&hdr, bo, e.Typ)
		if s, ok := e.Val.(string); ok {
			writeStr(s)
			continue
		}
		_ = binary.Write(&hdr, bo, e.Val)
	}

	var data bytes.Buffer
	for _, tn := range tensors {
		writeStr(tn.Name)
		_ = binary.Write(&hdr, bo, uint32(len(tn.Dims)))
		n := uint64(1)
		for _, d := range tn.Dims {
			_ = binary.Write(&hdr, bo, d)
			n *= d
		}

		_ = binary.Write(&hdr, bo, uint32(dtype.F32))
		_ = binary.Write(&hdr, bo, uint64(data.Len()))

		for i := range int(n) {
			_ = binary.Write(&data, bo, fill(tn.Name, i))
		}

		for data.Len()%alignment != 0 {
			data.WriteByte(0)
		}
	}

	for hdr.Len()%alignment != 0 {
		hdr.WriteByte(0)
	}

	return append(hdr.Bytes(), data.Bytes()...)
}
