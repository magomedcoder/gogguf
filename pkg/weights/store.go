package weights

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/format"
	"github.com/magomedcoder/gogguf/pkg/quant"
)

// Store holds model tensors loaded lazily by name.
type Store struct {
	reader *format.Reader
	raw    map[string][]byte
	floats map[string][]float32
	info   map[string]*format.TensorInfo
}

// New creates a weight store backed by a GGUF reader.
func New(r *format.Reader) *Store {
	return &Store{
		reader: r,
		raw:    make(map[string][]byte),
		floats: make(map[string][]float32),
		info:   make(map[string]*format.TensorInfo),
	}
}

// Reader returns the underlying GGUF reader.
func (s *Store) Reader() *format.Reader {
	return s.reader
}

// Raw returns the tensor's raw bytes (cached).
func (s *Store) Raw(name string) ([]byte, error) {
	if b, ok := s.raw[name]; ok {
		return b, nil
	}

	info, err := s.Info(name)
	if err != nil {
		return nil, err
	}

	b, err := LoadRawView(info)
	if err != nil {
		return nil, fmt.Errorf("weights %q: %w", name, err)
	}

	s.raw[name] = b

	return b, nil
}

// Info returns the tensor description (cached).
func (s *Store) Info(name string) (*format.TensorInfo, error) {
	if info, ok := s.info[name]; ok {
		return info, nil
	}

	info, err := s.reader.TensorInfo(name)
	if err != nil {
		return nil, err
	}
	s.info[name] = info

	return info, nil
}

// Floats loads and dequantizes a tensor (norm weights, etc.).
func (s *Store) Floats(name string) ([]float32, error) {
	if f, ok := s.floats[name]; ok {
		return f, nil
	}

	info, err := s.Info(name)
	if err != nil {
		return nil, err
	}

	raw, err := s.Raw(name)
	if err != nil {
		return nil, err
	}

	f, err := quant.ToFloat32(info.Type, raw, int(info.ValuesCount()))
	if err != nil {
		return nil, err
	}

	s.floats[name] = f
	return f, nil
}
