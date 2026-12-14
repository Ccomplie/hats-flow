#!/usr/bin/env bash
set -e

# One-click reproduction script for the HATS-Flow main benchmark tables
# (8 datasets x 3 seeds: 1, 2, 3).

# Exchange
python train.py --config configs/exchange.yaml --seed 1
python evaluate.py --run-dir outputs/exchange_s1
python train.py --config configs/exchange.yaml --seed 2
python evaluate.py --run-dir outputs/exchange_s2
python train.py --config configs/exchange.yaml --seed 3
python evaluate.py --run-dir outputs/exchange_s3

# ILI
python train.py --config configs/ili.yaml --seed 1
python evaluate.py --run-dir outputs/ili_s1
python train.py --config configs/ili.yaml --seed 2
python evaluate.py --run-dir outputs/ili_s2
python train.py --config configs/ili.yaml --seed 3
python evaluate.py --run-dir outputs/ili_s3

# ECL
python train.py --config configs/ecl.yaml --seed 1
python evaluate.py --run-dir outputs/ecl_s1
python train.py --config configs/ecl.yaml --seed 2
python evaluate.py --run-dir outputs/ecl_s2
python train.py --config configs/ecl.yaml --seed 3
python evaluate.py --run-dir outputs/ecl_s3

# Solar
python train.py --config configs/solar.yaml --seed 1
python evaluate.py --run-dir outputs/solar_s1
python train.py --config configs/solar.yaml --seed 2
python evaluate.py --run-dir outputs/solar_s2
python train.py --config configs/solar.yaml --seed 3
python evaluate.py --run-dir outputs/solar_s3

# PEMS04
python train.py --config configs/pems04.yaml --seed 1
python evaluate.py --run-dir outputs/pems04_s1
python train.py --config configs/pems04.yaml --seed 2
python evaluate.py --run-dir outputs/pems04_s2
python train.py --config configs/pems04.yaml --seed 3
python evaluate.py --run-dir outputs/pems04_s3

# PEMS08
python train.py --config configs/pems08.yaml --seed 1
python evaluate.py --run-dir outputs/pems08_s1
python train.py --config configs/pems08.yaml --seed 2
python evaluate.py --run-dir outputs/pems08_s2
python train.py --config configs/pems08.yaml --seed 3
python evaluate.py --run-dir outputs/pems08_s3

# Taxi
python train.py --config configs/taxi.yaml --seed 1
python evaluate.py --run-dir outputs/taxi_s1
python train.py --config configs/taxi.yaml --seed 2
python evaluate.py --run-dir outputs/taxi_s2
python train.py --config configs/taxi.yaml --seed 3
python evaluate.py --run-dir outputs/taxi_s3

# Wikipedia
python train.py --config configs/wikipedia.yaml --seed 1
python evaluate.py --run-dir outputs/wikipedia_s1
python train.py --config configs/wikipedia.yaml --seed 2
python evaluate.py --run-dir outputs/wikipedia_s2
python train.py --config configs/wikipedia.yaml --seed 3
python evaluate.py --run-dir outputs/wikipedia_s3
