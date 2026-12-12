package qwen4

import "fmt"

// forwardPrefillChunks runs serial-token prefill in nBatch-sized outer chunks.
// GDN/QSA/PLE caches update per token so startPos remains correct across chunks.
func (m *Model) forwardPrefillChunks(tokenIDs []int, startPos int) ([]float32, error) {
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("qwen4: empty input")
	}

	chunk := m.nBatch
	if chunk < 1 {
		chunk = 1
	}

	var logits []float32
	var err error
	for i := 0; i < len(tokenIDs); {
		end := min(i+chunk, len(tokenIDs))

		for j := i; j < end; j++ {
			logits, err = m.forwardToken(tokenIDs[j], startPos+j)
			if err != nil {
				return nil, err
			}
		}
		i = end
	}

	return logits, nil
}
