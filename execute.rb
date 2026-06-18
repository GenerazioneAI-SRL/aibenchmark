#!/usr/bin/env ruby

def benchmark(n, times)
  num = n * times
  `./aibenchmark -concurrency #{num} -conversations #{num} -json benchmark_#{num}.json > output_#{num}.txt`
end

benchmark 1,1

(1..10).each do |x|
  benchmark x,100
end

benchmark 2000,1
