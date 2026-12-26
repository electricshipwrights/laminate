package lam

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// RuntimeFaultError represents a non-fatal runtime fault (`fault_bits != 0`, §6.1 G6)
// reported identically across the VM, 64-bit C99 (`TargetC`), `c-emu` (`TargetCEmu`), and Apple Metal (`TargetMetal`).
type RuntimeFaultError struct {
	Fault   FaultMask
	Backend string
}

func (e *RuntimeFaultError) Error() string {
	desc := describeFaultMask(e.Fault)
	if e.Backend != "" {
		return fmt.Sprintf("LaminateFault [%s]: %s (%s)", e.Backend, e.Fault.String(), desc)
	}
	return fmt.Sprintf("LaminateFault: %s (%s)", e.Fault.String(), desc)
}

func describeFaultMask(m FaultMask) string {
	if m == FaultNone {
		return "no fault"
	}
	var parts []string
	if m&FaultDivZero != 0 {
		parts = append(parts, "division by zero / modulo by zero")
	}
	if m&FaultDomain != 0 {
		parts = append(parts, "domain error: sqrt: negative (< -1e-6), ln/rsqrt <= 0, sin/cos radian domain [-2^33, 2^33], or floorI32/toI32 outside [-2^31, 2^31-1]")
	}
	if m&FaultNonFinite != 0 {
		parts = append(parts, "non-finite NaN or Inf value")
	}
	if m&FaultOOB != 0 {
		parts = append(parts, "out of bounds: at: index or shift3d:by: dims")
	}
	if m&FaultNoConverge != 0 {
		parts = append(parts, "solver did not converge")
	}
	return strings.Join(parts, "; ")
}

// ExtractRuntimeFault extracts the unified `FaultMask` from a runtime (or compile-time) fault error.
func ExtractRuntimeFault(err error) (FaultMask, bool) {
	if err == nil {
		return FaultNone, false
	}
	var rf *RuntimeFaultError
	if errors.As(err, &rf) {
		return rf.Fault, true
	}
	var cf *CompileTimeFaultError
	if errors.As(err, &cf) {
		return cf.Fault, true
	}
	return FaultNone, false
}

// ParseFaultMask parses a `|`-separated `LaminateFault` specification from `problems.json`
// (e.g. `"FAULT_DIV_ZERO"`, `"FAULT_OOB"`, `"FAULT_DIV_ZERO|FAULT_DOMAIN"`).
func ParseFaultMask(spec string) (FaultMask, error) {
	s := strings.TrimSpace(spec)
	if s == "" || s == "FAULT_NONE" {
		return FaultNone, nil
	}
	var mask FaultMask
	for _, tok := range strings.Split(s, "|") {
		t := strings.TrimSpace(tok)
		switch t {
		case "FAULT_DIV_ZERO":
			mask |= FaultDivZero
		case "FAULT_DOMAIN":
			mask |= FaultDomain
		case "FAULT_NONFINITE":
			mask |= FaultNonFinite
		case "FAULT_OOB":
			mask |= FaultOOB
		case "FAULT_NOCONVERGE":
			mask |= FaultNoConverge
		default:
			return FaultNone, fmt.Errorf("unknown fault flag %q in %q (expected FAULT_DIV_ZERO, FAULT_DOMAIN, FAULT_NONFINITE, FAULT_OOB, or FAULT_NOCONVERGE)", t, spec)
		}
	}
	if mask == FaultNone {
		return FaultNone, fmt.Errorf("empty fault specification %q", spec)
	}
	return mask, nil
}

// parseSpecialJSONFloat parses numeric JSON values or special IEEE string tokens (`"NaN"`, `"Inf"`, `"+Inf"`, `"-Inf"`).
func parseSpecialJSONFloat(raw any) (float64, bool) {
	switch v := raw.(type) {
	case float64:
		return v, true
	case string:
		switch strings.TrimSpace(v) {
		case "NaN", "+NaN", "-NaN", "nan":
			return math.NaN(), true
		case "Inf", "+Inf", "Infinity", "+Infinity", "inf", "+inf":
			return math.Inf(1), true
		case "-Inf", "-Infinity", "-inf":
			return math.Inf(-1), true
		}
	}
	return 0, false
}

// parseRunnerFaultOutput checks compiled C99 / `c-emu` / Metal runner stderr/stdout for `LAM_FAULT_BITS=0x...`
// or `LAM_G5_MISMATCH` and converts non-zero fault exits into `*RuntimeFaultError`.
func parseRunnerFaultOutput(backend string, out string) error {
	if strings.Contains(out, "LAM_G5_MISMATCH") {
		return fmt.Errorf("%s G5 determinism check failed: repeat kernel execution was not bit-identical (%s)",
			backend, strings.TrimSpace(out))
	}
	const prefix = "LAM_FAULT_BITS=0x"
	if idx := strings.Index(out, prefix); idx >= 0 {
		hexPart := out[idx+len(prefix):]
		end := 0
		for end < len(hexPart) {
			ch := hexPart[end]
			if (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') {
				end++
			} else {
				break
			}
		}
		if end > 0 {
			if bits, err := strconv.ParseUint(hexPart[:end], 16, 32); err == nil && bits != 0 {
				return &RuntimeFaultError{
					Fault:   FaultMask(bits),
					Backend: backend,
				}
			}
		}
	}
	return nil
}

// attachFaultToValue recursively ORs `f` onto every scalar leaf (and `ArrFault`) of `v`.
func attachFaultToValue(v Value, f FaultMask) Value {
	if f == FaultNone {
		return v
	}
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool:
		v.Fault |= f
		return v
	case KindPair:
		l := attachFaultToValue(*v.Left, f)
		r := attachFaultToValue(*v.Right, f)
		v.Left = &l
		v.Right = &r
		v.Fault |= f
		return v
	case KindShape:
		cp := make([]Value, len(v.Fields))
		for i, fv := range v.Fields {
			cp[i] = attachFaultToValue(fv, f)
		}
		v.Fields = cp
		v.Fault |= f
		return v
	case KindArray:
		cp := make([]Value, len(v.Elems))
		for i, ev := range v.Elems {
			cp[i] = attachFaultToValue(ev, f)
		}
		v.Elems = cp
		v.Fault |= f
		return v
	case KindZeroCot:
		v.Fault |= f
		return v
	default:
		return v
	}
}

// collectFinalValueFault aggregates value-carried `Fault` bits across all output leaves of `v`,
// plus `FaultNonFinite` if any output float leaf is `NaN` or `±Inf` (§6.1).
func collectFinalValueFault(v Value) FaultMask {
	switch v.Kind {
	case KindQuot:
		return FaultNone
	case KindZeroCot:
		return v.Fault
	case KindFloat, KindFloat64, KindFloatLit:
		m := v.Fault
		if v.Kind == KindFloatLit {
			m |= v.F32OnlyFault
		}
		if math.IsNaN(v.F64) || math.IsInf(v.F64, 0) {
			m |= FaultNonFinite
		}
		return m
	case KindInt, KindBool:
		return v.Fault
	case KindPair:
		return v.Fault | collectFinalValueFault(*v.Left) | collectFinalValueFault(*v.Right)
	case KindShape:
		m := v.Fault
		for _, fv := range v.Fields {
			m |= collectFinalValueFault(fv)
		}
		return m
	case KindArray:
		m := v.Fault
		for _, ev := range v.Elems {
			m |= collectFinalValueFault(ev)
		}
		return m
	default:
		return v.Fault
	}
}
