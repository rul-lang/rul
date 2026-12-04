package main

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	maxKeyLen  = 256
	maxBodyLen = 65536
)

type kvShard struct {
	mu   sync.RWMutex
	data map[string][]byte
}

type shardedKV struct {
	shards []kvShard
}

func newShardedKV(n int) *shardedKV {
	shards := make([]kvShard, n)
	for i := range shards {
		shards[i].data = make(map[string][]byte, 2048)
	}
	return &shardedKV{shards: shards}
}

func fnv1a64(s string) uint64 {
	var h uint64 = 0xcbf29ce484222325
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 0x0100000001b3
	}
	return h
}

func (kv *shardedKV) shardFor(key string) *kvShard {
	idx := fnv1a64(key) % uint64(len(kv.shards))
	return &kv.shards[idx]
}

func isKeyChar(b byte) bool {
	return (b >= 'a' && b <= 'z') ||
		(b >= 'A' && b <= 'Z') ||
		(b >= '0' && b <= '9') ||
		b == '_' || b == '.' || b == ':' || b == '~' || b == '-'
}

func validKey(k string) bool {
	if len(k) == 0 || len(k) > maxKeyLen {
		return false
	}
	for i := 0; i < len(k); i++ {
		if !isKeyChar(k[i]) {
			return false
		}
	}
	return true
}

func writePlain(w http.ResponseWriter, code int, body []byte) {
	w.Header().Set("Content-Type", "text/plain")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(code)
	_, _ = w.Write(body)
}

func main() {
	port := 0
	workers := 4
	if len(os.Args) >= 2 {
		p, err := strconv.Atoi(os.Args[1])
		if err != nil || p < 0 || p > 65535 {
			os.Exit(1)
		}
		port = p
	}
	if len(os.Args) >= 3 {
		w, err := strconv.Atoi(os.Args[2])
		if err != nil || w < 1 || w > 8 {
			os.Exit(1)
		}
		workers = w
	}

	kv := newShardedKV(workers)
	ln, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		os.Exit(1)
	}
	tcpAddr, ok := ln.Addr().(*net.TCPAddr)
	if !ok {
		os.Exit(1)
	}

	var srv *http.Server
	var shutdownOnce sync.Once
	shutdownDone := make(chan struct{})

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if path == "/health" {
			if r.Method != http.MethodGet {
				writePlain(w, http.StatusMethodNotAllowed, []byte("method not allowed"))
				return
			}
			writePlain(w, http.StatusOK, []byte("ok"))
			return
		}
		if path == "/shutdown" {
			if r.Method != http.MethodPost {
				writePlain(w, http.StatusMethodNotAllowed, []byte("method not allowed"))
				return
			}
			w.Header().Set("Connection", "close")
			writePlain(w, http.StatusOK, []byte("shutting down"))
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			shutdownOnce.Do(func() {
				go func() {
					ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
					defer cancel()
					_ = srv.Shutdown(ctx)
					close(shutdownDone)
				}()
			})
			return
		}
		if strings.HasPrefix(path, "/kv/") {
			key := path[4:]
			if !validKey(key) {
				writePlain(w, http.StatusBadRequest, []byte("bad request"))
				return
			}
			sh := kv.shardFor(key)
			switch r.Method {
			case http.MethodGet:
				sh.mu.RLock()
				val, found := sh.data[key]
				var cp []byte
				if found {
					cp = make([]byte, len(val))
					copy(cp, val)
				}
				sh.mu.RUnlock()
				if !found {
					writePlain(w, http.StatusNotFound, []byte("not found"))
					return
				}
				writePlain(w, http.StatusOK, cp)
				return
			case http.MethodPut:
				if r.ContentLength > maxBodyLen {
					writePlain(w, http.StatusRequestEntityTooLarge, []byte("payload too large"))
					return
				}
				body, err := io.ReadAll(io.LimitReader(r.Body, maxBodyLen+1))
				if err != nil {
					writePlain(w, http.StatusBadRequest, []byte("bad request"))
					return
				}
				if len(body) > maxBodyLen {
					writePlain(w, http.StatusRequestEntityTooLarge, []byte("payload too large"))
					return
				}
				sh.mu.Lock()
				sh.data[key] = body
				sh.mu.Unlock()
				writePlain(w, http.StatusOK, []byte("ok"))
				return
			case http.MethodDelete:
				sh.mu.Lock()
				_, existed := sh.data[key]
				if existed {
					delete(sh.data, key)
				}
				sh.mu.Unlock()
				if !existed {
					writePlain(w, http.StatusNotFound, []byte("not found"))
					return
				}
				writePlain(w, http.StatusOK, []byte("deleted"))
				return
			default:
				writePlain(w, http.StatusMethodNotAllowed, []byte("method not allowed"))
				return
			}
		}
		writePlain(w, http.StatusNotFound, []byte("not found"))
	})

	srv = &http.Server{
		Handler:        handler,
		MaxHeaderBytes: 8192,
	}

	fmt.Printf("READY %d\n", tcpAddr.Port)
	_ = os.Stdout.Sync()

	if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
		os.Exit(1)
	}
	<-shutdownDone
}
