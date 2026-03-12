#!/bin/bash
set -e

echo "Installing Python dependencies..."
pip install --upgrade pip setuptools wheel
pip install -r backend/requirements.txt

echo "Creating necessary directories..."
mkdir -p backend/uploads
mkdir -p backend/vectorstore

echo "Build completed successfully!"
