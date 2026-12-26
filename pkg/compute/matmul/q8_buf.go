package matmul

import "sync"

var q8BufPool = sync.Pool{}

func getQ8Buf(n int) []byte {
	if v := q8BufPool.Get(); v != nil {
		b := v.([]byte)
		if cap(b) >= n {
			return b[:n]
		}
	}

	return make([]byte, n)
}

func putQ8Buf(b []byte) {
	if b == nil {
		return
	}
	
	q8BufPool.Put(b[:cap(b)])
}
