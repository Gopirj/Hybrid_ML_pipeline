# Makefile for the Hybrid Python/C ML Pipeline

CC      = gcc
CFLAGS  = -O3 -march=native -ffast-math -Wall
LDFLAGS = -lm

.PHONY: all lib train export infer clean

all: lib infer

## Step 1 – compile shared library (also called automatically by train.py)
lib: libconv2d.so

libconv2d.so: conv2d.c conv2d.h
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $<
	@echo "[make] libconv2d.so ready"

## Step 2 – compile standalone inference binary
infer: infer.c conv2d.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
	@echo "[make] infer binary ready"

## Step 3 – run full pipeline end-to-end
pipeline: lib infer
	python train.py
	python export_weights.py best_model.pt weights.bin
	python export_samples.py 10 sample_images.bin
	./infer weights.bin sample_images.bin

clean:
	rm -f libconv2d.so infer *.o *.pyc
	rm -f best_model.pt weights.bin weights_manifest.json sample_images.bin
