package qwen4

// Cache holds GDN recurrent state, QSA KV, indexer keys, and PLE history.
type Cache struct {
	cfg Config
	pos int

	// per GDN layer
	gdnConv [][]float32 // [layer][(k-1)*conv_dim] causal conv history
	gdnSSM  [][]float32 // [layer][state elems]

	// per QSA layer: growing KV
	qsaK [][]float32 // [layer][seq*kvDim]
	qsaV [][]float32
	qsaN []int // filled length

	// indexer raw keys per QSA layer [layer][seq*idxKey]
	idxK [][]float32
	idxN []int

	// PLE token window + dilated conv history
	pleTokens []int
	pleConv   []float32 // hist * hc_dim
}

func NewCache(cfg Config) *Cache {
	c := &Cache{
		cfg:       cfg,
		gdnConv:   make([][]float32, cfg.NumLayersAll),
		gdnSSM:    make([][]float32, cfg.NumLayersAll),
		qsaK:      make([][]float32, cfg.NumLayersAll),
		qsaV:      make([][]float32, cfg.NumLayersAll),
		qsaN:      make([]int, cfg.NumLayersAll),
		idxK:      make([][]float32, cfg.NumLayersAll),
		idxN:      make([]int, cfg.NumLayersAll),
		pleTokens: make([]int, 0, 64),
	}

	convHist := (cfg.SSMConvKernel - 1) * cfg.ConvDim()
	ssmElems := cfg.SSMStateElems()
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	for il := 0; il < cfg.NumLayersAll; il++ {
		if cfg.IsRecurrent(il) {
			c.gdnConv[il] = make([]float32, convHist)
			c.gdnSSM[il] = make([]float32, ssmElems)
		} else {
			c.qsaK[il] = make([]float32, 0, kvDim*64)
			c.qsaV[il] = make([]float32, 0, kvDim*64)
			c.idxK[il] = make([]float32, 0, cfg.IndexerKeyLen*64)
		}
	}

	if cfg.hasPLE() {
		hist := (cfg.PLEConvKernel - 1) * cfg.PLENgramSize
		c.pleConv = make([]float32, hist*cfg.HCDim())
	}

	return c
}

func (c *Cache) Reset() {
	c.pos = 0
	c.pleTokens = c.pleTokens[:0]
	for il := range c.gdnConv {
		clear(c.gdnConv[il])
		clear(c.gdnSSM[il])
		c.qsaK[il] = c.qsaK[il][:0]
		c.qsaV[il] = c.qsaV[il][:0]
		c.qsaN[il] = 0
		c.idxK[il] = c.idxK[il][:0]
		c.idxN[il] = 0
	}
	clear(c.pleConv)
}

func (c *Cache) Advance() {
	c.pos++
}

func (c *Cache) Pos() int {
	return c.pos
}

func (c *Cache) AppendQSA(layer int, k, v []float32) {
	c.qsaK[layer] = append(c.qsaK[layer], k...)
	c.qsaV[layer] = append(c.qsaV[layer], v...)
	c.qsaN[layer]++
}

func (c *Cache) AppendIndexerK(layer int, k []float32) {
	c.idxK[layer] = append(c.idxK[layer], k...)
	c.idxN[layer]++
}

func (c *Cache) PushPLEToken(tok int) {
	c.pleTokens = append(c.pleTokens, tok)
}
