//go:build amd64

#include "textflag.h"

DATA ·q8_127<>+0(SB)/4, $127.0
GLOBL ·q8_127<>(SB), RODATA, $4

DATA ·q8_sign<>+0(SB)/4, $0x80000000
GLOBL ·q8_sign<>(SB), RODATA, $4

// pack order fix: setr_epi32(0,4,1,5,2,6,3,7)
DATA ·q8_packperm<>+0(SB)/4, $0
DATA ·q8_packperm<>+4(SB)/4, $4
DATA ·q8_packperm<>+8(SB)/4, $1
DATA ·q8_packperm<>+12(SB)/4, $5
DATA ·q8_packperm<>+16(SB)/4, $2
DATA ·q8_packperm<>+20(SB)/4, $6
DATA ·q8_packperm<>+24(SB)/4, $3
DATA ·q8_packperm<>+28(SB)/4, $7
GLOBL ·q8_packperm<>(SB), RODATA, $32

// func quantizeRowQ8_0AVX2Asm(dst *byte, x *float32, nBlocks int)
// AVX2 + F16C quantize_row_q8_0 (same layout as ggml).
TEXT ·quantizeRowQ8_0AVX2Asm(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ nBlocks+16(FP), R8
	TESTQ R8, R8
	JZ qdone

	VBROADCASTSS ·q8_sign<>(SB), Y14
	VMOVDQU ·q8_packperm<>(SB), Y13
	VMOVSS ·q8_127<>(SB), X12

qblock:
	VMOVUPS 0(SI), Y0
	VMOVUPS 32(SI), Y1
	VMOVUPS 64(SI), Y2
	VMOVUPS 96(SI), Y3

	// max abs
	VANDNPS Y0, Y14, Y4
	VANDNPS Y1, Y14, Y5
	VMAXPS Y5, Y4, Y4
	VANDNPS Y2, Y14, Y5
	VMAXPS Y5, Y4, Y4
	VANDNPS Y3, Y14, Y5
	VMAXPS Y5, Y4, Y4

	VEXTRACTF128 $1, Y4, X5
	VMAXPS X5, X4, X4
	VMOVHLPS X4, X4, X5
	VMAXPS X5, X4, X4
	VMOVSHDUP X4, X5
	VMAXSS X5, X4, X4 // amax in X4

	// d = amax/127, id = 127/amax (0 if amax==0)
	VDIVSS X12, X4, X5 // d
	VXORPS X6, X6, X6
	VUCOMISS X6, X4
	JE qzero
	VDIVSS X4, X12, X6 // id
	JMP qscale
qzero:
	VXORPS X5, X5, X5
	VXORPS X6, X6, X6
qscale:
	// store fp16 scale
	VCVTPS2PH $0, X5, X7
	VMOVD X7, AX
	MOVW AX, (DI)

	VBROADCASTSS X6, Y6
	VMULPS Y6, Y0, Y0
	VMULPS Y6, Y1, Y1
	VMULPS Y6, Y2, Y2
	VMULPS Y6, Y3, Y3

	VROUNDPS $0, Y0, Y0
	VROUNDPS $0, Y1, Y1
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3

	VCVTPS2DQ Y0, Y0
	VCVTPS2DQ Y1, Y1
	VCVTPS2DQ Y2, Y2
	VCVTPS2DQ Y3, Y3

	VPACKSSDW Y1, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPACKSSWB Y2, Y0, Y0
	VPERMD Y0, Y13, Y0
	VMOVDQU Y0, 2(DI)

	ADDQ $128, SI
	ADDQ $34, DI
	SUBQ $1, R8
	JNZ qblock

qdone:
	VZEROUPPER
	RET
