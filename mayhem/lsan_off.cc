// Disable LeakSanitizer for every fuzz/standalone binary (leaks are not the bug class fuzzed here;
// equations cannot be freed by design). ASan and UBSan stay fully active.
extern "C" int __lsan_is_turned_off() { return 1; }
