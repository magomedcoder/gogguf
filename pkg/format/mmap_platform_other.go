//go:build !windows

package format

type platformMmap struct{}

func (platformMmap) unmap() {}
