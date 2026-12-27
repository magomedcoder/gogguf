//go:build amd64

#include "textflag.h"

// func dotStrideBlockAVX2Asm(dst *float32, d int, weights *float32, v *float32, vStride, n int) d is a multiple of 8. dst must already be zeroed.
TEXT ·dotStrideBlockAVX2Asm(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ d+8(FP), R8
	MOVQ weights+16(FP), SI
	MOVQ v+24(FP), BX
	MOVQ vStride+32(FP), R9
	SHLQ $2, R9
	MOVQ n+40(FP), R10

	TESTQ R10, R10
	JZ    strideblkdone

strideblkt:
	VBROADCASTSS (SI), Y15
	MOVQ DI, DX
	MOVQ BX, CX
	MOVQ R8, R11

strideblki:
	VMOVUPS (DX), Y0
	VMOVUPS (CX), Y1
	VFMADD231PS Y1, Y15, Y0
	VMOVUPS Y0, (DX)
	ADDQ $32, DX
	ADDQ $32, CX
	SUBQ $8, R11
	JNZ  strideblki

	ADDQ $4, SI
	ADDQ R9, BX
	SUBQ $1, R10
	JNZ  strideblkt

strideblkdone:
	VZEROUPPER
	RET

// func scoresQKAVX2Asm(dst *float32, q *float32, k *float32, kStride, headDim, nKeys int, scale float32) headDim is a multiple of 8.
TEXT ·scoresQKAVX2Asm(SB), NOSPLIT, $0-52
	MOVQ    dst+0(FP), R10
	MOVQ    q+8(FP), R11
	MOVQ    k+16(FP), DI
	MOVQ    kStride+24(FP), R9
	SHLQ    $2, R9
	MOVQ    headDim+32(FP), R8
	MOVQ    nKeys+40(FP), R12
	VBROADCASTSS scale+48(FP), Y14

	TESTQ R12, R12
	JZ    qkdone

qkk:
	MOVQ   R11, SI
	MOVQ   DI, CX
	MOVQ   R8, DX
	VXORPS Y0, Y0, Y0

qkdim:
	VMOVUPS (SI), Y1
	VFMADD231PS (CX), Y1, Y0
	ADDQ $32, SI
	ADDQ $32, CX
	SUBQ $8, DX
	JNZ  qkdim

	VEXTRACTF128 $1, Y0, X1
	VADDPS       X0, X1, X0
	VSHUFPS      $0x4E, X0, X0, X1
	VADDPS       X0, X1, X0
	VSHUFPS      $0xB1, X0, X0, X1
	VADDSS       X0, X1, X0
	VMULSS       X14, X0, X0
	MOVSS        X0, (R10)

	ADDQ $4, R10
	ADDQ R9, DI
	SUBQ $1, R12
	JNZ  qkk

qkdone:
	VZEROUPPER
	RET
