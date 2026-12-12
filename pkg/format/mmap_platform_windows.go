//go:build windows

package format

import "syscall"

// platformMmap holds MapViewOfFile base for UnmapViewOfFile.
type platformMmap struct {
	winAddr uintptr
}

func (p *platformMmap) unmap() {
	if p.winAddr != 0 {
		_ = syscall.UnmapViewOfFile(p.winAddr)
		p.winAddr = 0
	}
}
