package matmul

import (
	"fmt"

	cvec "github.com/magomedcoder/gogguf/pkg/compute/vec"

	"github.com/magomedcoder/gogguf/pkg/quant"
)

// MatMulMatInto W [rows*cols] * X [batch*cols] -> out [batch*rows] X and out are contiguous vectors (token b at offset b*cols / b*rows)
func MatMulMatInto(matrix []float32, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols {
		return fmt.Errorf("compute: x too short for batch=%d", batch)
	}

	if len(out) < batch*rows {
		return fmt.Errorf("compute: out too short for batch=%d", batch)
	}

	if len(matrix) < rows*cols {
		return fmt.Errorf("compute: matrix too short")
	}

	cvec.ParallelForRows(rows, func(rowStart, rowEnd int) {
		for r := rowStart; r < rowEnd; r++ {
			row := matrix[r*cols : (r+1)*cols]
			for b := range batch {
				out[b*rows+r] = cvec.Dot(row, x[b*cols:(b+1)*cols])
			}
		}
	})
	return nil
}

// MatMulMatQ8_0Into - Q8_0 prefill: quantize activations, then 4-row * 2-token Q8*Q8 GEMM.
func MatMulMatQ8_0Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols {
		return fmt.Errorf("compute: x too short for batch=%d", batch)
	}

	if len(out) < batch*rows {
		return fmt.Errorf("compute: out too short for batch=%d", batch)
	}

	if cols%quant.QK8_0 != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, quant.QK8_0)
	}

	blocksPerRow := cols / quant.QK8_0
	want := rows * blocksPerRow * quant.BlockQ8_0Size
	if len(raw) < want {
		return fmt.Errorf("compute: Q8_0 matrix too short")
	}

	if batch == 1 {
		return MatMulVecQ8_0Into(raw, rows, cols, x[:cols], out[:rows])
	}

	if quant.Q8_0GEMVUsesQuantActs() {
		return matMulMatQ8_0QuantActs(raw, rows, cols, x, batch, out, blocksPerRow)
	}

	cvec.ParallelForRows(rows, func(rowStart, rowEnd int) {
		var w [quant.QK8_0]float32
		for r := rowStart; r < rowEnd; r++ {
			rowOff := r * blocksPerRow * quant.BlockQ8_0Size
			for b := range batch {
				out[b*rows+r] = 0
			}
			for blk := range blocksPerRow {
				block := raw[rowOff+blk*quant.BlockQ8_0Size:]
				vecOff := blk * quant.QK8_0
				// Prefill: dequant weight block once, then SIMD-dot all tokens.
				d := quant.FP16ToFP32(uint16(block[0]) | uint16(block[1])<<8)
				qs := block[2:]
				for i := range quant.QK8_0 {
					w[i] = d * float32(int8(qs[i]))
				}
				for b := range batch {
					out[b*rows+r] += cvec.Dot(w[:], x[b*cols+vecOff:b*cols+vecOff+quant.QK8_0])
				}
			}
		}
	})
	return nil
}

func matMulMatQ8_0QuantActs(raw []byte, rows, cols int, x []float32, batch int, out []float32, blocksPerRow int) error {
	rowBytes := blocksPerRow * quant.BlockQ8_0Size
	xQ := getQ8Buf(batch * rowBytes)
	defer putQ8Buf(xQ)
	for b := range batch {
		if err := quant.QuantizeQ8_0Into(xQ[b*rowBytes:], x[b*cols:], cols); err != nil {
			return err
		}
	}

	cvec.ParallelForRows(rows, func(rowStart, rowEnd int) {
		stride := rowBytes
		r := rowStart
		for ; r+4 <= rowEnd; r += 4 {
			quant.GemmQ8_0Q8_0Tile4(raw[r*stride:], xQ, blocksPerRow, stride, rowBytes, batch, out[r:], rows)
		}
		
		for ; r < rowEnd; r++ {
			wRow := raw[r*stride:]
			for b := range batch {
				out[b*rows+r] = quant.DotRowQ8_0Q8_0Fast(wRow, xQ[b*rowBytes:], blocksPerRow)
			}
		}
	})

	return nil
}

// MatMulMatViaVecInto - batch via MatMulVecInto (any existing vec kernel)
func MatMulMatViaVecInto(batch int, rows, cols int, x, out []float32, mul func(vec, dst []float32) error) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	for b := range batch {
		if err := mul(x[b*cols:(b+1)*cols], out[b*rows:(b+1)*rows]); err != nil {
			return err
		}
	}

	return nil
}

// MatMulMatQ8_1Into - W[Q8_1] * X[batch] -> out[batch*rows]
func MatMulMatQ8_1Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return MatMulMatViaVecInto(batch, rows, cols, x, out, func(vec, dst []float32) error {
		return MatMulVecQ8_1Into(raw, rows, cols, vec, dst)
	})
}

// MatMulMatQ4_0Into reads each Q4_0 block scale once, then dots all batch tokens
func MatMulMatQ4_0Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	if cols%quant.QK4_0 != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, quant.QK4_0)
	}

	blocksPerRow := cols / quant.QK4_0
	want := rows * blocksPerRow * quant.BlockQ4_0Size
	if len(raw) < want {
		return fmt.Errorf("compute: Q4_0 matrix too short")
	}

	return cvec.ParallelForRowsErr(rows, func(rowStart, rowEnd int) error {
		for r := rowStart; r < rowEnd; r++ {
			for b := range batch {
				out[b*rows+r] = 0
			}

			rowOff := r * blocksPerRow * quant.BlockQ4_0Size
			for blk := range blocksPerRow {
				block := raw[rowOff+blk*quant.BlockQ4_0Size:]
				d := quant.FP16ToFP32(uint16(block[0]) | uint16(block[1])<<8)
				qs := block[2:]
				vecOff := blk * quant.QK4_0
				for b := range batch {
					xb := x[b*cols+vecOff : b*cols+vecOff+quant.QK4_0]
					var sum float32
					for i := 0; i < quant.QK4_0; i += 2 {
						qb := qs[i/2]
						sum += d * float32(int(qb&0x0F)-8) * xb[i]
						sum += d * float32(int(qb>>4)-8) * xb[i+1]
					}

					out[b*rows+r] += sum
				}
			}
		}

		return nil
	})
}

// MatMulMatQ4_1Into reads each Q4_1 block scale once, then dots all batch tokens
func MatMulMatQ4_1Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	if cols%quant.QK4_1 != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, quant.QK4_1)
	}

	blocksPerRow := cols / quant.QK4_1
	want := rows * blocksPerRow * quant.BlockQ4_1Size
	if len(raw) < want {
		return fmt.Errorf("compute: Q4_1 matrix too short")
	}

	return cvec.ParallelForRowsErr(rows, func(rowStart, rowEnd int) error {
		for r := rowStart; r < rowEnd; r++ {
			for b := range batch {
				out[b*rows+r] = 0
			}

			rowOff := r * blocksPerRow * quant.BlockQ4_1Size
			for blk := range blocksPerRow {
				block := raw[rowOff+blk*quant.BlockQ4_1Size:]
				d := quant.FP16ToFP32(uint16(block[0]) | uint16(block[1])<<8)
				m := quant.FP16ToFP32(uint16(block[2]) | uint16(block[3])<<8)
				qs := block[4:]
				vecOff := blk * quant.QK4_1
				for b := range batch {
					xb := x[b*cols+vecOff : b*cols+vecOff+quant.QK4_1]
					var sum float32
					for i := 0; i < quant.QK4_1; i += 2 {
						qb := qs[i/2]
						sum += (d*float32(qb&0x0F) + m) * xb[i]
						sum += (d*float32(qb>>4) + m) * xb[i+1]
					}

					out[b*rows+r] += sum
				}
			}
		}

		return nil
	})
}

// MatMulMatQ5_0Into reads each Q5_0 block scale once, then dots all batch tokens
func MatMulMatQ5_0Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	if cols%quant.QK5_0 != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, quant.QK5_0)
	}

	blocksPerRow := cols / quant.QK5_0
	want := rows * blocksPerRow * quant.BlockQ5_0Size
	if len(raw) < want {
		return fmt.Errorf("compute: Q5_0 matrix too short")
	}

	return cvec.ParallelForRowsErr(rows, func(rowStart, rowEnd int) error {
		for r := rowStart; r < rowEnd; r++ {
			for b := range batch {
				out[b*rows+r] = 0
			}

			rowOff := r * blocksPerRow * quant.BlockQ5_0Size
			for blk := range blocksPerRow {
				block := raw[rowOff+blk*quant.BlockQ5_0Size:]
				d := quant.FP16ToFP32(uint16(block[0]) | uint16(block[1])<<8)
				qh := uint32(block[2]) | uint32(block[3])<<8 | uint32(block[4])<<16 | uint32(block[5])<<24
				qs := block[6:22]
				vecOff := blk * quant.QK5_0
				for b := range batch {
					xb := x[b*cols+vecOff : b*cols+vecOff+quant.QK5_0]
					var sum float32
					for j := range quant.QK5_0 / 2 {
						xh0 := ((qh >> uint(j)) << 4) & 0x10
						xh1 := (qh >> uint(j+12)) & 0x10
						q0 := int((uint32(qs[j]&0x0F) | xh0)) - 16
						q1 := int((uint32(qs[j]>>4) | xh1)) - 16
						sum += d * float32(q0) * xb[j]
						sum += d * float32(q1) * xb[j+16]
					}
					out[b*rows+r] += sum
				}
			}
		}

		return nil
	})
}

// MatMulMatQ5_1Into reads each Q5_1 block scale once, then dots all batch tokens
func MatMulMatQ5_1Into(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	if cols%quant.QK5_1 != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, quant.QK5_1)
	}

	blocksPerRow := cols / quant.QK5_1
	want := rows * blocksPerRow * quant.BlockQ5_1Size
	if len(raw) < want {
		return fmt.Errorf("compute: Q5_1 matrix too short")
	}

	return cvec.ParallelForRowsErr(rows, func(rowStart, rowEnd int) error {
		for r := rowStart; r < rowEnd; r++ {
			for b := range batch {
				out[b*rows+r] = 0
			}

			rowOff := r * blocksPerRow * quant.BlockQ5_1Size
			for blk := range blocksPerRow {
				block := raw[rowOff+blk*quant.BlockQ5_1Size:]
				d := quant.FP16ToFP32(uint16(block[0]) | uint16(block[1])<<8)
				m := quant.FP16ToFP32(uint16(block[2]) | uint16(block[3])<<8)
				qh := uint32(block[4]) | uint32(block[5])<<8 | uint32(block[6])<<16 | uint32(block[7])<<24
				qs := block[8:24]
				vecOff := blk * quant.QK5_1
				for b := range batch {
					xb := x[b*cols+vecOff : b*cols+vecOff+quant.QK5_1]
					var sum float32
					for j := range quant.QK5_1 / 2 {
						xh0 := ((qh >> uint(j)) << 4) & 0x10
						xh1 := (qh >> uint(j+12)) & 0x10
						q0 := int(uint32(qs[j]&0x0F) | xh0)
						q1 := int(uint32(qs[j]>>4) | xh1)
						sum += (d*float32(q0) + m) * xb[j]
						sum += (d*float32(q1) + m) * xb[j+16]
					}

					out[b*rows+r] += sum
				}
			}
		}

		return nil
	})
}

// MatMulMatQ2_KInto dequants each weight block once, then dots all batch tokens
func MatMulMatQ2_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ2_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ2_K(block)
	})
}

// MatMulMatQ3_KInto is MatMulMatQ2_KInto for Q3_K
func MatMulMatQ3_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ3_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ3_K(block)
	})
}

// MatMulMatQ8_KInto is MatMulMatQ2_KInto for Q8_K
func MatMulMatQ8_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ8_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ8_K(block)
	})
}

// MatMulMatQ4_KInto dequants each weight block once, then dots all batch tokens
func MatMulMatQ4_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ4_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ4_K(block)
	})
}

// MatMulMatQ5_KInto is MatMulMatQ4_KInto for Q5_K
func MatMulMatQ5_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ5_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ5_K(block)
	})
}

// MatMulMatQ6_KInto is MatMulMatQ4_KInto for Q6_K
func MatMulMatQ6_KInto(raw []byte, rows, cols int, x []float32, batch int, out []float32) error {
	return matMulMatKQuantInto(raw, rows, cols, x, batch, out, quant.QK_K, quant.BlockQ6_KSize, func(block []byte) ([quant.QK_K]float32, error) {
		return quant.DequantBlockQ6_K(block)
	})
}

func matMulMatKQuantInto(raw []byte, rows, cols int, x []float32, batch int, out []float32, qk, blockSize int, dequant func([]byte) ([quant.QK_K]float32, error)) error {
	if batch < 1 {
		return fmt.Errorf("compute: batch=%d", batch)
	}

	if len(x) < batch*cols || len(out) < batch*rows {
		return fmt.Errorf("compute: buffers too short for batch=%d", batch)
	}

	if cols%qk != 0 {
		return fmt.Errorf("compute: cols=%d not divisible by %d", cols, qk)
	}

	blocksPerRow := cols / qk
	want := rows * blocksPerRow * blockSize
	if len(raw) < want {
		return fmt.Errorf("compute: K-quant matrix too short")
	}

	return cvec.ParallelForRowsErr(rows, func(rowStart, rowEnd int) error {
		for r := rowStart; r < rowEnd; r++ {
			for b := range batch {
				out[b*rows+r] = 0
			}

			rowOff := r * blocksPerRow * blockSize
			for blk := range blocksPerRow {
				w, err := dequant(raw[rowOff+blk*blockSize:])
				if err != nil {
					return err
				}

				vecOff := blk * qk
				for b := range batch {
					out[b*rows+r] += cvec.Dot(w[:], x[b*cols+vecOff:b*cols+vecOff+qk])
				}
			}
		}

		return nil
	})
}
