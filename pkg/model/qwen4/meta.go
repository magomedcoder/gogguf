package qwen4

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/format"
)

func metaIntSlice(md format.Metadata, key string) ([]int, error) {
	v, err := md.Any(key)
	if err != nil {
		return nil, err
	}

	switch a := v.(type) {
	case []int32:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []uint32:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []int64:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []uint64:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []int16:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []uint16:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []int8:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []uint8:
		out := make([]int, len(a))
		for i, x := range a {
			out[i] = int(x)
		}
		return out, nil
	case []bool:
		out := make([]int, len(a))
		for i, x := range a {
			if x {
				out[i] = 1
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("qwen4: %s: unsupported array type %T", key, v)
	}
}

func metaUint64Slice(md format.Metadata, key string) ([]uint64, error) {
	v, err := md.Any(key)
	if err != nil {
		return nil, err
	}

	switch a := v.(type) {
	case []uint64:
		out := make([]uint64, len(a))
		copy(out, a)
		return out, nil
	case []int64:
		out := make([]uint64, len(a))
		for i, x := range a {
			if x < 0 {
				return nil, fmt.Errorf("qwen4: %s[%d]=%d negative", key, i, x)
			}

			out[i] = uint64(x)
		}
		return out, nil
	case []uint32:
		out := make([]uint64, len(a))
		for i, x := range a {
			out[i] = uint64(x)
		}

		return out, nil
	case []int32:
		out := make([]uint64, len(a))
		for i, x := range a {
			if x < 0 {
				return nil, fmt.Errorf("qwen4: %s[%d]=%d negative", key, i, x)
			}
			out[i] = uint64(x)
		}

		return out, nil
	default:
		return nil, fmt.Errorf("qwen4: %s: unsupported array type %T", key, v)
	}
}

func metaBoolSlice(md format.Metadata, key string, n int) ([]bool, error) {
	v, err := md.Any(key)
	if err != nil {
		return nil, err
	}

	out := make([]bool, n)
	switch a := v.(type) {
	case []bool:
		if len(a) < n {
			return nil, fmt.Errorf("qwen4: %s has %d entries, need %d", key, len(a), n)
		}

		copy(out, a[:n])

		return out, nil
	case []uint8:
		if len(a) < n {
			return nil, fmt.Errorf("qwen4: %s has %d entries, need %d", key, len(a), n)
		}

		for i := range n {
			out[i] = a[i] != 0
		}

		return out, nil
	case []int32:
		if len(a) < n {
			return nil, fmt.Errorf("qwen4: %s has %d entries, need %d", key, len(a), n)
		}

		for i := range n {
			out[i] = a[i] != 0
		}

		return out, nil
	case []uint32:
		if len(a) < n {
			return nil, fmt.Errorf("qwen4: %s has %d entries, need %d", key, len(a), n)
		}

		for i := range n {
			out[i] = a[i] != 0
		}

		return out, nil
	default:
		return nil, fmt.Errorf("qwen4: %s: unsupported array type %T", key, v)
	}
}
