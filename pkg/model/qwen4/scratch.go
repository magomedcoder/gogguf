package qwen4

type scratch struct {
	// HC residual [hc][embd]
	hc [][]float32
	// mixed stream / block output
	mixed  []float32
	inject []float32
	block  []float32

	xn     []float32 // flattened hc*embd after grouped RMS
	lo     []float32 // HC low-rank
	gate   []float32
	tmp    []float32
	tmp2   []float32
	h      []float32 // embd work
	qkv    []float32 // max(conv_dim+val, q|gate + k + v)
	router []float32
	moeAcc []float32
	ffnG   []float32
	ffnU   []float32

	// GDN
	convBuf []float32 // conv_kernel-1 history concat
	qConv   []float32
	kConv   []float32
	vConv   []float32
	z       []float32
	beta    []float32
	alpha   []float32
	gdnOut  []float32

	// QSA
	q      []float32
	k      []float32
	v      []float32
	attnG  []float32
	idxQ   []float32
	idxK   []float32
	scores []float32
	sel    []int

	// PLE
	pleEmb  []float32
	pleKey  []float32
	pleVal  []float32
	pleWork []float32
}

func newScratch(cfg Config) scratch {
	emb := cfg.EmbeddingDim
	hcDim := cfg.HCDim()
	lr := cfg.HCLowRank
	convDim := cfg.ConvDim()
	valDim := cfg.ValDim()
	keyDim := cfg.KeyDim()
	qsaQ := cfg.NumHeads * cfg.HeadDim * 2 // q|gate
	qsaOut := cfg.NumHeads * cfg.HeadDim
	qsaKV := cfg.NumKVHeads * cfg.HeadDim
	idxQ := cfg.IndexerHeads * cfg.IndexerKeyLen
	pleHeads := cfg.PLENumHeads()
	pleDim := 0
	if pleHeads > 0 {
		pleDim = pleHeads * cfg.PLEHeadDim
	}
	work := max(hcDim, emb, convDim, valDim, qsaOut, qsaQ)

	s := scratch{
		hc:      make([][]float32, cfg.HCCount),
		mixed:   make([]float32, emb),
		inject:  make([]float32, cfg.HCCount),
		block:   make([]float32, emb),
		xn:      make([]float32, hcDim),
		lo:      make([]float32, lr),
		gate:    make([]float32, max(hcDim, qsaQ, valDim)),
		tmp:     make([]float32, work),
		tmp2:    make([]float32, max(emb, valDim, idxQ, cfg.SSMStateSize)),
		h:       make([]float32, emb),
		qkv:     make([]float32, max(convDim+valDim, qsaQ+qsaKV+qsaKV)),
		router:  make([]float32, max(cfg.ExpertCount, 1)),
		moeAcc:  make([]float32, emb),
		ffnG:    make([]float32, max(cfg.ExpertFFN, cfg.ExpertSharedFFN, 1)),
		ffnU:    make([]float32, max(cfg.ExpertFFN, cfg.ExpertSharedFFN, 1)),
		convBuf: make([]float32, convDim),
		qConv:   make([]float32, keyDim),
		kConv:   make([]float32, keyDim),
		vConv:   make([]float32, valDim),
		z:       make([]float32, valDim),
		beta:    make([]float32, cfg.SSMTimeRank),
		alpha:   make([]float32, cfg.SSMTimeRank),
		gdnOut:  make([]float32, valDim),
		q:       make([]float32, qsaOut),
		k:       make([]float32, qsaKV),
		v:       make([]float32, qsaKV),
		attnG:   make([]float32, qsaOut),
		idxQ:    make([]float32, idxQ),
		idxK:    make([]float32, cfg.IndexerKeyLen),
		scores:  make([]float32, 0),
		sel:     make([]int, 0, cfg.IndexerTopK+cfg.IndexerKPool),
		pleEmb:  make([]float32, max(pleDim, 1)),
		pleKey:  make([]float32, hcDim),
		pleVal:  make([]float32, emb),
		pleWork: make([]float32, hcDim),
	}

	for i := range s.hc {
		s.hc[i] = make([]float32, emb)
	}

	return s
}

func max(a int, bs ...int) int {
	m := a
	for _, b := range bs {
		if b > m {
			m = b
		}
	}

	return m
}
