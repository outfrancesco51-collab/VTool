# vtool_native (C++20)

Core nativo opzionale di VTool: hash percettivi **dHash/aHash** (dedup
quasi-duplicati di immagini/thumbnail), distanza di **Hamming**, **coseno**
e ranking **top-k** veloce (heap limitato, O(N·dim + N log k)).

- `include/vtool_native.hpp` — libreria header-only, nessuna dipendenza.
- `src/main.cpp` — CLI: una richiesta JSON per riga su stdin, una risposta
  JSON per riga su stdout (protocollo documentato in testa al file).
- `tests/test_native.cpp` — test C++ (assert), registrati in CTest.

Build:

```sh
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build
ctest --test-dir native/build
# oppure senza CMake:
g++ -std=c++20 -O2 -Inative/include native/src/main.cpp -o native/vtool_native
```

Da Python si usa `vtool.native_bridge` (`dhash`, `ahash`, `hamming`,
`cosine`, `topk_cosine`, `nearest_hashes`, `build_native`): se il binario
non c'è, un fallback Python puro con gli stessi algoritmi dà risultati
identici, quindi il nativo è solo un acceleratore, mai un requisito.
