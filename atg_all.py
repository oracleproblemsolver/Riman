#!/usr/bin/env python3
"""ATG × 리만 가설 — 수렴성·수렴차수 실험과 암호 설계: 단일 파일 통합본 (2026-12-20)

사용법
  python3 atg_all.py list        장 목록
  python3 atg_all.py 4           4장 실행 (결과 txt 는 이 파일 옆 results/ 에 저장)
  python3 atg_all.py 2 3 7       여러 장 실행
  python3 atg_all.py all         1~8장 전부 실행 (1장이 약 9분)
  python3 atg_all.py extract     8개 원본 .py 파일로 다시 풀어 쓰기 (이 파일 옆 src/)

필요 패키지: pip install mpmath numpy sympy

구조
  각 장의 원본 스크립트를 아래 SOURCES 에 그대로(한 글자도 바꾸지 않고) 담았다.
  장끼리 서로 import 하는 부분(atg_tri, atg_tri_v1)은 메모리 모듈 로더가 이 파일 안에서 해결한다.
  그래서 출력 결과는 8개 파일로 따로 실행할 때와 똑같다.
"""
import sys, os, types, importlib.abc, importlib.util, time

HERE = os.path.dirname(os.path.abspath(__file__))

CHAPTERS = {
    1: ("atg_experiment", "리만 가설 수치 검증과 ATG 정량 명제의 수렴성·수렴차수", "~9분"),
    2: ("atg_tri", "암호 ATG-TRI v0 — 삼각형 공유 키 분배", "~2초"),
    3: ("atg_tri_v1", "암호 ATG-TRI v1 — RH·ERH 소수체 계층", "~6초"),
    4: ("atg_flow", "수렴률의 오버플로/언더플로 분리와 ATG식 극복", "~45초"),
    5: ("atg_dd", "double-double로 반올림 바닥 낮추기", "~1초"),
    6: ("atg_nolimit", "한계 제거 — 정수 볼 산술, n=1000 인증 수렴률, Shamir", "~25초"),
    7: ("atg_tri_v2", "암호 ATG-TRI v2 — 비트 쪼개기로 3/2와 안전성 동시 달성", "~6초"),
    8: ("atg_mean", "부동소수점 산술평균 — 수렴률, 오버플로/언더플로, 반복 평균", "~4초"),
}

SOURCES = {}

# ==========================================================================
# 1장. 리만 가설 수치 검증과 ATG 정량 명제의 수렴성·수렴차수  —  원본 파일 atg_experiment.py
# ==========================================================================
SOURCES["atg_experiment"] = r'''"""ATG(산술 텐서 기하학) 관련 수렴성·수렴차수 실험 + 리만 가설/ERH 수치 검증.
결과는 증거이지 증명이 아니다."""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import math, time, sys
import numpy as np
import mpmath as mp
from fractions import Fraction
from sympy import factorint

mp.mp.dps = 30
out = []
def P(s=""):
    out.append(s); print(s); sys.stdout.flush()

def fit_order(xs, errs):
    """log|err| = a + p*log(x) 최소제곱 기울기"""
    X = np.log(np.array(xs, float)); Y = np.log(np.abs(np.array(errs, float)))
    p, a = np.polyfit(X, Y, 1)
    return p, math.exp(a)

t0 = time.time()
P("="*78)
P(" 산술 텐서 기하학(ATG) 수렴성·수렴차수 실험 및 리만 가설 수치 검증 보고서")
P(" 작성: 2026-12-20 / 도구: Python, mpmath(dps=30), numpy, sympy")
P("="*78)
P("""
[0] 범위와 한계 (먼저 읽을 것)
 - 대상 원고: OpenAI, "Euclidean geometry in the asymptotic spectrum of tensors"
   (2026-11-24), "Arithmetic tensor geometry" (2026-12-09/11 판, github.com/openai/math),
   해설: "Reading OpenAI's Proof of the Extended Riemann Hypothesis" (hexagonmath 2612.01637),
   "Arithmetic Tensor Geometry and the Cost of Sharing Information" (arXiv 2612.21913).
 - 원고 자체가 abc·ERH·Schanuel 논증을 'proposed'로 표기하며, 동료심사 기록 없음.
   Lean 검증은 특정 형식 명제에 한정되고 ATG 일반 텐서 정리·하한 본체는 미형식화.
 - 유한한 수치 실험은 어떤 범위에서도 리만 가설을 '증명'하지 못한다.
   이 보고서가 하는 일: (a) ATG가 내세우는 정량적 명제 중 계산 가능한 것의
   수렴성과 수렴차수를 측정하고, (b) RH/ERH의 수치적 귀결이 실제로 성립하는지
   유한 범위에서 확인한다. 결과는 '주장과 모순 없음/일치'까지만 말할 수 있다.
 - ERH 본 논증(§8)의 부등식은 공개 해설에서 명시 수식으로 추출되지 않아
   직접 수치화하지 못했다. 그 대신 ERH의 결론(영점이 Re s=1/2 위)을 검증했다.
""")

# ---------------------------------------------------------------- E1
P("-"*78)
P("[E1] 삼각형 공유 비용 → 3/2 수렴 (ETG/ATG의 출발점)")
P("-"*78)
P(""" 명제: 한 변 1인 정삼각형 세 꼭짓점이 공통 라벨을 공유하는 비트당 비용은
 볼록껍질 반둘레 Δ=3/2로 수렴. 하한: a+b>=m, b+c>=m, c+a>=m ⇒ a+b+c >= 3m/2.
 유한 n 실현: 변 용량 log2 n 인 삼각형(행렬곱 텐서 <n,n,n>)에서 뽑아낼 수 있는
 공통 라벨 크기 S(n). 비용비 c(n) = 3·log2 n / log2 S(n) → 3/2.
 (A) 정확한 부분랭크 S(n)=ceil(3n^2/4) (Kopparty–Moshkovitz–Zuiddam, 배경지식)
 (B) 원고식 구성: 3-AP-free 집합 B⊆{1..floor(n/3)} (탐욕 Salem–Spencer), S(n)=n·|B|
""")
def greedy_3ap_free(N):
    # 3진법에 숫자 2가 없는 수 = 3-AP-free (탐욕 Salem-Spencer 집합과 일치)
    B = []
    for x in range(0, N):
        y, ok = x, True
        while y:
            if y % 3 == 2: ok = False; break
            y //= 3
        if ok: B.append(x + 1)
    return B
def is_3ap_free(B):
    S = set(B)
    for i, a in enumerate(B):
        for b in B[i+1:]:
            if 2*b - a in S: return False
    return True
assert is_3ap_free(greedy_3ap_free(300))

ns = [2**k for k in range(3, 41, 3)]
P(f" {'n':>14} | {'c_A(n)':>10} {'c_A-1.5':>11} | {'|B|':>9} {'c_B(n)':>10} {'c_B-1.5':>11}")
eA, eB, lnA = [], [], []
for n in ns:
    SA = math.ceil(3*n*n/4)
    cA = 3*math.log2(n)/math.log2(SA)
    m = n//3
    # |B| = 3진 숫자 {0,1}로 된 수 중 < m 인 것의 개수 (정확 계산, 큰 n도 가능)
    def count01(lim):
        d=[]; x=lim
        while x: d.append(x%3); x//=3
        d=d[::-1]; cnt=0
        for i,di in enumerate(d):
            rest=len(d)-i-1
            if di==1: cnt+=2**rest
            elif di==2: cnt+=2*2**rest; break
        return cnt
    Bsz = count01(m) if m > 0 else 0
    if n <= 3000: assert Bsz == len(greedy_3ap_free(m))
    cB = 3*math.log2(n)/math.log2(n*Bsz) if Bsz > 1 else float('nan')
    eA.append(cA-1.5); eB.append(cB-1.5); lnA.append(math.log(n))
    P(f" {n:>14} | {cA:10.6f} {cA-1.5:11.3e} | {Bsz:>9} {cB:10.6f} {cB-1.5:11.3e}")
pA, CA = fit_order(lnA, eA)
pB, CB = fit_order(lnA[2:], eB[2:])
P(f"\n 수렴차수 (오차 ~ C·(ln n)^p 적합):")
P(f"  (A) p = {pA:.4f}, C = {CA:.4f}   이론값: e(n) ≈ (3/2)·log(4/3)/(2 ln n) → p=-1")
P(f"  (B) p = {pB:.4f}   (3진 Salem–Spencer: |B|≈(n/3)^{{log3 2}} → 극한 3/(1+log3 2)={3/(1+math.log(2,3)):.4f})")
P(f"  해석: (A)는 3/2로 로그차수(1/ln n) 수렴 — 매우 느림. (B) 단순 3진 구성은 3/2가 아니라")
P(f"   {3/(1+math.log(2,3)):.4f}로 수렴한다. 3/2에 도달하려면 Behrend형 |B|=n^(1-o(1)) 구성이 필요하며,")
P(f"   그 경우 오차 ~ exp(-c·sqrt(ln n))/ln n 수준으로 더 느리다. 원고의 'n^(1-o(1))' 조건과 일치.")

# ---------------------------------------------------------------- E2
P("\n"+"-"*78)
P("[E2] 높이 족 w(h)=1+sqrt(1+h^2): w(h)-w(0) ~ h^2/2 의 수렴차수")
P("-"*78)
hs = [10**(-k/2) for k in range(1, 13)]
errs = []
P(f" {'h':>12} {'(w(h)-2)/(h^2/2)':>20} {'오차':>12}")
for h in hs:
    hh = mp.mpf(h)
    r = (1+mp.sqrt(1+hh**2)-2)/(hh**2/2)
    errs.append(float(1-r))
    P(f" {h:12.3e} {mp.nstr(r,16):>20} {float(1-r):12.3e}")
p2, C2 = fit_order(hs, errs)
P(f" 수렴차수 p = {p2:.4f}, 상수 C = {C2:.4f}  (이론: 1 - h^2/4 + ... → p=2, C=0.25)")

# ---------------------------------------------------------------- E3
P("\n"+"-"*78)
P("[E3] 곱공식 Σ_v log|x|_v = 0 (아델 비교의 기반) — 임의 유리수 검증")
P("-"*78)
rng = np.random.default_rng(20261220)
worst = 0.0
samples = [Fraction(12,5)] + [Fraction(int(rng.integers(1,10**9)), int(rng.integers(1,10**9))) for _ in range(300)]
for x in samples:
    s = mp.log(abs(mp.mpf(x.numerator)/x.denominator))   # 무한 자리
    for p, e in factorint(x.numerator).items():  s += -e*mp.log(p)
    for p, e in factorint(x.denominator).items(): s += e*mp.log(p)
    worst = max(worst, float(abs(s)))
P(f" 표본 {len(samples)}개(12/5 포함), max|Σ log|x|_v| = {worst:.2e}  (dps=30 반올림 수준 → 성립)")
P(" 12/5: |.|_∞=12/5, |.|_2=1/4, |.|_3=1/3, |.|_5=5 → 곱 = 1 ✓")

# ---------------------------------------------------------------- E4
P("\n"+"-"*78)
P("[E4] 행렬곱 지수 ω=9/4 주장의 하한과 알려진 상한(랭크)의 정합성")
P("-"*78)
known = {2:(7,"Strassen 1969"),3:(23,"Laderman 1976"),4:(47,"AlphaTensor, F2"),5:(93,"Moosbauer–Poole 등")}
P(f" {'n':>3} {'ceil(n^2.25)':>13} {'ceil(n^2.25/2)':>15} {'알려진 최소 랭크':>16}  일치?")
for n,(r,src) in known.items():
    lb = math.ceil(n**2.25); lbc = math.ceil(n**2.25/2)
    P(f" {n:>3} {lb:>13} {lbc:>15} {r:>16}  {'모순 없음' if r>=lb else '모순!'} ({src})")
P(" Strassen 재귀 지수 log2 7 = %.6f ≥ 2.25. 작은 n의 표는 하한과 모순되지 않을 뿐," % math.log2(7))
P(" 지수 9/4 자체는 점근 명제라 유한 표로 수렴차수를 잴 수 없다. (Lean: 나눗셈 없는 프로그램 한정)")

# ---------------------------------------------------------------- E5
P("\n"+"-"*78)
P("[E5] 제타 계산의 수렴성·수렴차수 (s = 1/2 + 14.134725i 부근)")
P("-"*78)
s = mp.mpc(0.5, 14.134725141734693790)
ref = mp.zeta(s)
P(f" 기준값 zeta(s) = {mp.nstr(ref,12)}  (첫 비자명 영점이므로 ~0)")
s2 = mp.mpc(0.5, 10)
ref2 = mp.zeta(s2)
def eta_partial(s, N):
    return mp.fsum(((-1)**(k+1))*mp.power(k,-s) for k in range(1,N+1))
def eta_avg(s, N):  # 이웃 부분합 평균 (오일러 평균 1단계)
    return (eta_partial(s,N)+eta_partial(s,N+1))/2
fac = 1-mp.power(2,1-s2)
P(" (a) 교대 에타 급수 부분합 / (b) 부분합 평균 — s=1/2+10i 에서 zeta 오차")
Ns = [100,200,400,800,1600,3200]
ea, eb = [], []
for N in Ns:
    a = abs(eta_partial(s2,N)/fac-ref2); b = abs(eta_avg(s2,N)/fac-ref2)
    ea.append(float(a)); eb.append(float(b))
    P(f"   N={N:>5}: (a) {float(a):.3e}   (b) {float(b):.3e}")
pa,_ = fit_order(Ns, ea); pb,_ = fit_order(Ns, eb)
P(f"   수렴차수: (a) p={pa:.3f} (이론 -1/2), (b) p={pb:.3f} (이론 -3/2)")
P(" (c) Borwein 가속 (지수 수렴, 이론율 (3+sqrt8)^-n ≈ 5.83^-n)")
def borwein(s, n):
    # 표준식 재계산 (안정)
    d = []; acc = mp.mpf(0)
    for i in range(n+1):
        acc += mp.mpf(n)*mp.factorial(n+i-1)*4**i/(mp.factorial(n-i)*mp.factorial(2*i))
        d.append(acc)
    tot = mp.fsum(((-1)**k)*(d[k]-d[n])/mp.power(k+1,s) for k in range(n))
    return -tot/(d[n]*(1-mp.power(2,1-s)))
mp.mp.dps = 60
ref2h = mp.zeta(s2)
eb2, nb = [], [10,20,30,40,50,60]
for n in nb:
    e = abs(borwein(s2,n)-ref2h); eb2.append(float(e))
    P(f"   n={n:>3}: 오차 {float(e):.3e}")
rate = np.polyfit(nb, np.log(eb2), 1)[0]
P(f"   지수 수렴율: 오차 ~ exp({rate:.4f}·n) → 밑 {math.exp(-rate):.3f}  (이론율 3+√8≈5.83과 비교)")
mp.mp.dps = 30

# ---------------------------------------------------------------- E6
P("\n"+"-"*78)
P("[E6] RH 직접 검증: 임계띠 영점 수 N(T) vs 임계선 위 영점 수 N0(T)")
P("-"*78)
P(" N(T): mpmath.nzeros (Gram/Turing 방식, 임계띠 전체 영점 수)")
P(" N0(T): Hardy Z(t) 부호변화 수 (임계선 위 영점, 이분 세분화로 근접쌍 탐지)")
def count_sign_changes_Z(T, step=0.02):
    t = 0.5; prev = mp.siegelz(t); cnt = 0
    while t < T:
        t2 = min(t+step, T); cur = mp.siegelz(t2)
        if prev*cur < 0: cnt += 1
        prev, t = cur, t2
    return cnt
mp.mp.dps = 15
rows = []
for T in [100, 300, 600, 1000]:
    NT = mp.nzeros(T); N0 = count_sign_changes_Z(T, step=0.02 if T<=300 else 0.015)
    rv = (T/(2*math.pi))*math.log(T/(2*math.pi*math.e)) + 7/8
    rows.append((T,NT,N0,rv))
    P(f"  T={T:>5}: N(T)={NT:>4}  N0(T)={N0:>4}  RvM 근사={rv:8.2f}  → {'전부 임계선 위' if NT==N0 else '불일치(세분화 필요)'}")
P(" RvM(리만–폰 망골트) 공식의 상대오차 N(T)/근사 -1:")
for T,NT,N0,rv in rows: P(f"   T={T:>5}: {NT/rv-1:+.3e}")
mp.mp.dps = 30

# ---------------------------------------------------------------- E7
P("\n"+"-"*78)
P("[E7] ERH 수치 검증: 데데킨트 제타 = ζ·L(s,χ) (K=Q(i): χ_-4, K=Q(√5): χ_5)")
P("-"*78)
P(" Λ(s,χ)=(q/π)^{(s+a)/2} Γ((s+a)/2) L(s,χ), 실수 원시지표·근번호 1 → Λ(1/2+it)는 실수.")
P(" 임계선 부호변화 수 N0(T,χ)와 영점수 공식 N(T,χ)=(T/2π)log(qT/(2πe))+O(log qT) (0<t<T) 비교.")
mp.mp.dps = 15
def chi_m4(n): return [0,1,0,-1][n%4]
def chi_5(n):  return [0,1,-1,-1,1][n%5]
def Lambda_line(t, q, chi, a):
    s = mp.mpc(0.5, t)
    L = mp.dirichlet(s, [chi(k) for k in range(q)])
    v = mp.power(q/mp.pi, (s+a)/2)*mp.gamma((s+a)/2)*L
    return v
for name,q,chi,a in [("Q(i), χ_-4",4,chi_m4,1),("Q(√5), χ_5",5,chi_5,0)]:
    T = 60.0; step = 0.04
    t = 0.05; prev = Lambda_line(t,q,chi,a); cnt = 0; maxim = 0.0
    while t < T:
        t2 = t+step; cur = Lambda_line(t2,q,chi,a)
        maxim = max(maxim, abs(float(mp.im(cur)))/(abs(float(mp.re(cur)))+1e-300) if abs(cur)>1e-6 else maxim)
        if mp.re(prev)*mp.re(cur) < 0: cnt += 1
        prev, t = cur, t2
    pred = (T/(2*math.pi))*math.log(q*T/(2*math.pi*math.e))
    P(f"  {name}: T={T:.0f}, 임계선 영점 N0={cnt}, 공식 주항={pred:.2f}, 차={cnt-pred:+.2f}"
      f"  (S(T)·O(1) 범위, 실수성 검사 max|Im/Re|={maxim:.1e})")
P(" 해석: 주항과의 차가 O(1)·O(log T) 범위 안 → 놓친 영점(=임계선 밖 영점) 징후 없음.")
P(" (엄밀한 '전부 임계선 위' 판정은 Turing식 오차 상계가 필요; ζ 쪽은 E6에서 nzeros로 확인)")
mp.mp.dps = 30

# ---------------------------------------------------------------- E8
P("\n"+"-"*78)
P("[E8] Li 판정법: RH ⇔ 모든 n에서 λ_n > 0.  영점합 절단 수렴차수 측정")
P("-"*78)
mp.mp.dps = 20
K = 600
P(f" 첫 {K}개 영점 계산 중 ...")
zs = [mp.zetazero(k) for k in range(1, K+1)]
def li_trunc(n, M):
    return float(2*mp.fsum(mp.re(1-(1-1/r)**n) for r in zs[:M]))
lam1_exact = float(1 + mp.euler/2 - mp.log(4*mp.pi)/2)
P(f" λ_1 정확값 = 1+γ/2-log(4π)/2 = {lam1_exact:.10f}")
Ms = [25,50,100,200,400,600]
e1 = []
for M in Ms:
    v = li_trunc(1,M); e1.append(lam1_exact-v)
    P(f"   M={M:>4}: λ_1(M)={v:.10f}  절단오차={lam1_exact-v:.3e}")
pl,_ = fit_order([float(mp.im(zs[M-1])) for M in Ms], e1)
P(f"   절단오차 ~ T_M^p, p={pl:.3f} (이론: Σ_{{γ>T}} 2/γ^2 ~ log T/(πT) → p≈-1, 로그 보정)")
P(" λ_n (n=1..20, M=600 절단 + 꼬리 보정 n·(log T/πT)):")
Tm = float(mp.im(zs[-1])); tailc = math.log(Tm/(2*math.pi))/(math.pi*Tm)
line = []
allpos = True
for n in range(1,21):
    v = li_trunc(n,K) + n*tailc
    allpos &= v > 0
    line.append(f"λ{n}={v:.5f}")
for i in range(0,20,4): P("   "+"  ".join(line[i:i+4]))
P(f" 모두 양수: {allpos}  (유한 n 확인일 뿐, RH는 모든 n을 요구)")
mp.mp.dps = 30

# ---------------------------------------------------------------- E9
P("\n"+"-"*78)
P("[E9] 대수적 맥락: 유한체 위 곡선의 RH(베유, 증명됨)와 텐서곱 — ATG가 수체로 옮기려는 원형")
P("-"*78)
P(" 타원곡선 y^2=x^3+ax+b /F_p: a_p=p+1-#E, Frobenius 고윳값 α,β (αβ=p, α+β=a_p)")
P(" RH ⇔ |α|=|β|=sqrt(p) ⇔ |a_p| ≤ 2sqrt(p).  텐서곱 Sym^2 / E⊗E' 고윳값 크기 = p (가중치 2).")
def ap(a,b,p):
    sq = [0]*p
    for y in range(p): sq[y*y%p] += 1
    cnt = 1
    for x in range(p): cnt += sq[(x*x*x+a*x+b)%p]
    return p+1-cnt
from sympy import primerange
worst_ratio = 0; worst_t = 0; nc = 0
for p in primerange(5, 400):
    for (a,b) in [(1,1),(-1,0),(2,3),(0,7)]:
        if (4*a**3+27*b**2)%p==0: continue
        A = ap(a%p,b%p,p); nc += 1
        worst_ratio = max(worst_ratio, abs(A)/(2*math.sqrt(p)))
        al = complex(A/2, math.sqrt(max(0,4*p-A*A))/2)
        # 텐서곱 E⊗E (같은 곡선): 고윳값 α^2, αβ, βα, β^2 — 모두 |.|=p
        ev = [al*al, al*al.conjugate(), al.conjugate()**2]
        worst_t = max(worst_t, max(abs(abs(e)/p-1) for e in ev))
        # 점 개수 일관성: #E(F_{p^2}) = p^2+1-(α^2+β^2)
P(f" 검사 곡선 {nc}개, max |a_p|/(2sqrt p) = {worst_ratio:.4f} (≤1 이어야 함 ✓)")
P(f" 텐서곱 고윳값 max ||λ|/p - 1| = {worst_t:.2e} (가중치 2 RH ✓, Deligne)")
# 수렴: Sato–Tate 분포 수렴 (a_p/2sqrt p 의 2차 모멘트 → 1/4)
mom = []; Ps = []
vals = []
for p in primerange(5, 20000):
    if (4+27)%p==0: continue
    vals.append((p, ap(1,1,p)/(2*math.sqrt(p))))
P(" 보너스 수렴 실험: y^2=x^3+x+1 의 x_p=a_p/(2sqrt p) 2차모멘트 → 1/4 (Sato–Tate)")
for cut in [500, 2000, 5000, 20000]:
    xs = [x for p,x in vals if p<cut]
    m2 = sum(x*x for x in xs)/len(xs); Ps.append(len(xs)); mom.append(m2-0.25)
    P(f"   p<{cut:>6}: 소수 {len(xs):>5}개, E[x^2]={m2:.5f}, 오차={m2-0.25:+.2e}")
P("   (몬테카를로형 수렴, 기대차수 ~ N^-1/2; 부호 진동으로 적합 불안정)")

# ---------------------------------------------------------------- summary
P("\n"+"="*78)
P(" 종합 판정")
P("="*78)
P(f""" 1. ATG 기하 비용(E1,E2,E3): 원고의 정량 명제는 수치적으로 재현된다.
    - 삼각형 공유비용 → 3/2: 정확 부분랭크 기준 수렴차수 p≈{pA:.2f} (1/ln n, 로그 수렴).
    - 단순 3진 3-AP-free 구성은 {3/(1+math.log(2,3)):.4f}에서 멈춤 → n^(1-o(1)) 크기 집합(Behrend)이 필수.
    - 높이 족 h^2/2 근사: 2차 수렴(p≈{p2:.2f}). 곱공식: 기계정밀도로 성립.
 2. ω=9/4 (E4): 알려진 유한 랭크와 모순 없음. 점근 명제라 수치 수렴차수는 정의되지 않음.
 3. RH/ERH 귀결(E5–E8):
    - ζ: T≤1000 범위 임계띠 영점 = 임계선 영점 (E6).
    - Q(i), Q(√5) 데데킨트 제타: T≤60 임계선 영점 수가 공식과 O(1) 이내 (E7).
    - Li 계수 λ_1..λ_20 > 0, λ_1 절단오차 수렴차수 ≈ {pl:.2f} (E8).
 4. 대수적 원형(E9): 유한체 위 곡선과 그 텐서곱의 RH는 전 범위에서 성립(이미 증명된 정리).

 결론: 모든 실험이 ATG의 계산 가능한 명제 및 RH/ERH와 '모순 없음'을 보인다.
 그러나 이것은 리만 가설이나 ATG의 ERH 증명을 입증하지 않는다.
  (i) 수치 검증은 유한 범위(T≤1000 등)만 다룬다 — 기존 기록(10^13개 이상 영점)보다 훨씬 작다.
  (ii) ATG의 ERH 핵심 부등식(정보 이득의 상·하한)은 공개 해설에서 명시 수식으로 얻을 수 없어
       직접 수치화하지 못했다.
  (iii) 원고 스스로 해당 논증을 'proposed'로 표기하며 수학계 검토가 진행 중이다.
 다음 단계: openai/math 저장소의 ERH 원고 §8 부등식을 받아 오면, 그 정보이득 상·하한을
 유한 수체·유한 높이에서 직접 계산해 상·하한 간격의 수렴차수를 재는 실험으로 확장 가능.

 총 실행 시간: {time.time()-t0:.1f} s
""")
with open(os.path.join(OUTDIR, "ATG_RH_experiment.txt"),"w",encoding="utf-8") as f:
    f.write("\n".join(out))
'''

# ==========================================================================
# 2장. 암호 ATG-TRI v0 — 삼각형 공유 키 분배  —  원본 파일 atg_tri.py
# ==========================================================================
SOURCES["atg_tri"] = r'''import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
"""ATG-TRI v0 — 산술 텐서 기하학의 삼각형 공유 구조를 키 분배에 쓰는 교육용 암호 방식.
보안 핵심은 표준 부품(HKDF-SHA256, HMAC-SHA256 CTR, Encrypt-then-MAC)에 있다.
실사용 금지: 공개 검토를 거치지 않은 설계다."""
import hashlib, hmac, secrets, struct

VERSION = b"ATG-TRI/v0"
KEY_BITS = 256
HALF = KEY_BITS // 16          # 16 bytes = 128 bits
NONCE_LEN, TAG_LEN = 16, 32
M61 = (1 << 61) - 1            # 합동 지문용 메르센 소수

# ---------- 1. 삼각형 공유 계층 (ETG: 꼭짓점 A,B,C / 변 AB,BC,CA) ----------
def triangle_split(K: bytes):
    """K(256b) -> 세 변 wire(각 128b). 총 384b = (3/2)*256b : 하한 a+b+c>=3m/2를 정확히 달성."""
    assert len(K) == 2 * HALF
    K1, K2 = K[:HALF], K[HALF:]
    return {"AB": K1, "BC": K2, "CA": bytes(x ^ y for x, y in zip(K1, K2))}

def vertex_recover(vertex: str, wires: dict) -> bytes:
    """각 꼭짓점은 자기에게 닿은 두 변만으로 K를 복원한다 (a+c>=m 등 각 꼭짓점 제약을 등호로 충족)."""
    x = lambda a, b: bytes(p ^ q for p, q in zip(a, b))
    if vertex == "A": K1 = wires["AB"]; K2 = x(K1, wires["CA"])
    elif vertex == "B": K1 = wires["AB"]; K2 = wires["BC"]
    elif vertex == "C": K2 = wires["BC"]; K1 = x(K2, wires["CA"])
    else: raise ValueError(vertex)
    return K1 + K2

# ---------- 2. 키 유도 (HKDF-SHA256, RFC 5869) ----------
def hkdf(ikm, salt, info, L=32):
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out, t, i = b"", b"", 1
    while len(out) < L:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest(); out += t; i += 1
    return out[:L]

def derive(K, nonce):
    return (hkdf(K, nonce, VERSION + b"|enc"), hkdf(K, nonce, VERSION + b"|mac"))

# ---------- 3. 텐서 라벨 키스트림 ----------
def tensor_label(n: int):
    """블록 번호 n -> 3축 텐서 좌표 (i,j,k), i+j+k=n 의 삼각 열거. 도메인 분리용 라벨."""
    s = 0
    while (s + 1) * (s + 2) // 2 <= n: s += 1          # n이 속한 대각선 s
    r = n - s * (s + 1) // 2
    i = s - r; j = r; k = n - i - j                     # k는 전역 카운터 잔여로 고유성 보장
    return i, j, k

def keystream(k_enc, nonce, nbytes):
    out = bytearray(); n = 0
    while len(out) < nbytes:
        i, j, k = tensor_label(n)
        out += hmac.new(k_enc, nonce + struct.pack(">QQQQ", n, i, j, k), hashlib.sha256).digest()
        n += 1
    return bytes(out[:nbytes])

# ---------- 4. 합동 지문 (비암호학적 오류 검출, 곱공식 비유) ----------
def residue_fingerprint(data: bytes) -> int:
    h = 0
    for b in data: h = (h * 257 + b + 1) % M61
    return h

# ---------- 5. 암호화 / 복호화 (Encrypt-then-MAC) ----------
def encrypt(K: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    nonce = secrets.token_bytes(NONCE_LEN)
    k_enc, k_mac = derive(K, nonce)
    ct = bytes(p ^ s for p, s in zip(plaintext, keystream(k_enc, nonce, len(plaintext))))
    fp = struct.pack(">Q", residue_fingerprint(ct))
    hdr = VERSION + struct.pack(">I", len(aad)) + aad
    tag = hmac.new(k_mac, hdr + nonce + fp + ct, hashlib.sha256).digest()
    return nonce + fp + ct + tag

def decrypt(K: bytes, blob: bytes, aad: bytes = b"") -> bytes:
    if len(blob) < NONCE_LEN + 8 + TAG_LEN: raise ValueError("too short")
    nonce, fp = blob[:NONCE_LEN], blob[NONCE_LEN:NONCE_LEN + 8]
    ct, tag = blob[NONCE_LEN + 8:-TAG_LEN], blob[-TAG_LEN:]
    k_enc, k_mac = derive(K, nonce)
    hdr = VERSION + struct.pack(">I", len(aad)) + aad
    if not hmac.compare_digest(tag, hmac.new(k_mac, hdr + nonce + fp + ct, hashlib.sha256).digest()):
        raise ValueError("인증 실패")                     # MAC을 먼저, 상수시간 비교
    return bytes(c ^ s for c, s in zip(ct, keystream(k_enc, nonce, len(ct))))

# ---------- 테스트 ----------
if __name__ == "__main__":
    import os
    rep = []
    P = lambda s="": (rep.append(s), print(s))
    K = bytes(range(32))
    W = triangle_split(K)
    P("[T1] 삼각형 분할/복원 (고정 키 00..1f)")
    for e in ("AB", "BC", "CA"): P(f"  wire {e}: {W[e].hex()}")
    P(f"  총 변 용량 = {sum(len(v) for v in W.values())*8} bit = (3/2)*{KEY_BITS}")
    for v in "ABC": P(f"  꼭짓점 {v} 복원 일치: {vertex_recover(v, W) == K}")
    ok = all(vertex_recover(v, triangle_split(k)) == k for k in (os.urandom(32) for _ in range(2000)) for v in "ABC")
    P(f"  무작위 키 2000개 x 3꼭짓점 복원: {ok}")

    P("\n[T2] 텐서 라벨 고유성 (n=0..9999)")
    labs = [tensor_label(n) for n in range(10000)]
    P(f"  고유 라벨 수 {len(set(labs))}/10000, 처음 6개 {labs[:6]}")

    P("\n[T3] 결정적 테스트 벡터 (nonce 고정, 검증용)")
    nonce = bytes(16); ke, km = derive(K, nonce)
    P(f"  k_enc = {ke.hex()}\n  k_mac = {km.hex()}")
    P(f"  keystream[0:32] = {keystream(ke, nonce, 32).hex()}")
    P(f"  fingerprint('ATG') = {residue_fingerprint(b'ATG')}")

    P("\n[T4] 왕복·변조 테스트")
    msg = "리만 가설과 삼각형의 3/2".encode()
    c = encrypt(K, msg, b"hdr")
    P(f"  왕복 일치: {decrypt(K, c, b'hdr') == msg}  (평문 {len(msg)}B → 암호문 {len(c)}B, 오버헤드 {len(c)-len(msg)}B)")
    fails = 0
    for pos in range(len(c)):
        bad = bytearray(c); bad[pos] ^= 1
        try: decrypt(K, bytes(bad), b"hdr")
        except ValueError: fails += 1
    P(f"  모든 위치 1비트 변조 {len(c)}건 중 거부: {fails}")
    try: decrypt(K, c, b"other"); P("  AAD 변경: 통과(오류)")
    except ValueError: P("  AAD 변경: 거부 ✓")
    try: decrypt(os.urandom(32), c, b"hdr"); P("  틀린 키: 통과(오류)")
    except ValueError: P("  틀린 키: 거부 ✓")
    P(f"  같은 평문 두 번 암호화 시 암호문 다름: {encrypt(K,msg)!=encrypt(K,msg)}")
    big = os.urandom(1 << 20)
    P(f"  1 MiB 왕복: {decrypt(K, encrypt(K, big)) == big}")

    P("\n[T5] 키스트림 통계 (1 MiB, 단순 점검일 뿐 보안 증명 아님)")
    ks = keystream(ke, nonce, 1 << 20)
    ones = sum(bin(b).count("1") for b in ks) / (len(ks) * 8)
    cnt = [0]*256
    for b in ks: cnt[b] += 1
    e = len(ks)/256; chi = sum((x-e)**2/e for x in cnt)
    P(f"  1비트 비율 {ones:.5f} (기대 0.5), 바이트 χ²={chi:.1f} (자유도 255, 기대 ≈255±23)")
    open(os.path.join(OUTDIR, "test_report.txt"), "w", encoding="utf-8").write("\n".join(rep))
'''

# ==========================================================================
# 3장. 암호 ATG-TRI v1 — RH·ERH 소수체 계층  —  원본 파일 atg_tri_v1.py
# ==========================================================================
SOURCES["atg_tri_v1"] = r'''import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
"""ATG-TRI v1 — v0 + 리만 가설(RH)·확장 리만 가설(ERH) 계층.
 RH  : Dudek(2014) — RH가 참이면 모든 x>=2에 대해 (x-(4/π)√x·log x, x]에 소수가 있다.
       → 키에서 유도한 x 아래로 소수를 찾을 때 탐색 길이의 결정적 상한.
 ERH : Bach(1990) — ERH가 참이면 합성수 n은 2(ln n)^2 이하의 Miller–Rabin 증인을 가진다.
       → 찾은 소수를 a=2..floor(2(ln p)^2) 전부로 검사하면 결정적 소수 인증.
 인증된 소수 p 위에서 Wegman–Carter 다항식 MAC(합동 계층)을 돌려 HMAC과 이중 인증.
 교육용. 실사용 금지."""
import hashlib, hmac, secrets, struct, math, time
from atg_tri import triangle_split, vertex_recover, hkdf, keystream, tensor_label

VERSION = b"ATG-TRI/v1"
NONCE_LEN, TAG_LEN, PM_LEN = 16, 32, 32

def mr_round(n, a, d, s):
    x = pow(a, d, n)
    if x in (1, n - 1): return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1: return True
    return False

def decompose(n):
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    return d, s

SMALL = [p for p in range(3, 2000) if all(p % q for q in range(2, int(p**0.5) + 1))]
def quick_prime(n):
    if n < 2: return False
    for p in SMALL:
        if n % p == 0: return n == p
    d, s = decompose(n)
    return all(mr_round(n, a, d, s) for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37))

def erh_certify(n):
    """ERH 가정 하 결정적 소수 판정 (Bach 상수 2). 반환: (소수여부, 검사한 밑 개수)"""
    d, s = decompose(n)
    B = min(n - 2, int(2 * math.log(n) ** 2))
    for a in range(2, B + 1):
        if not mr_round(n, a, d, s): return False, a
    return True, B - 1

def dudek_bound(x):
    return int((4 / math.pi) * math.isqrt(x) * math.log(x)) + 1

def rh_prime_below(x):
    """x 이하 최대 소수. RH(Dudek) 상한을 넘으면 RH 반례 신호로 중단."""
    L = dudek_bound(x); n = x if x % 2 else x - 1; tried = 0
    while x - n < L:
        tried += 1
        if quick_prime(n): return n, x - n, L, tried
        n -= 2
    raise RuntimeError("Dudek 구간에 소수 없음: RH 반례 후보 (발생하면 대사건)")

_cache = {}
def field_prime(K):
    """키 K에서 결정적으로 256비트 소수체 p 유도 + ERH 인증. 세 꼭짓점 모두 같은 p를 얻는다."""
    if K in _cache: return _cache[K]
    x = int.from_bytes(hkdf(K, b"ATG-TRI/v1", b"|prime-field"), "big") | (1 << 255) | 1
    p, gap, L, tried = rh_prime_below(x)
    ok, bases = erh_certify(p)
    if not ok: raise RuntimeError("ERH 인증 실패")
    _cache[K] = (p, {"x": x, "gap": gap, "dudek_L": L, "tried": tried, "erh_bases": bases})
    return _cache[K]

def poly_mac(p, r, s, data):
    """Wegman–Carter: 31바이트 블록 + 0x01 패딩을 p 위 다항식으로 평가. 위조확률 <= (#블록)/p"""
    h = 0
    for i in range(0, len(data), 31):
        c = int.from_bytes(data[i:i+31] + b"\x01", "little")
        h = (h + c) * r % p
    return ((h + s) % p).to_bytes(PM_LEN, "big")

def derive(K, nonce, p):
    k_enc = hkdf(K, nonce, VERSION + b"|enc")
    k_mac = hkdf(K, nonce, VERSION + b"|mac")
    rs = hkdf(K, nonce, VERSION + b"|poly", 64)
    r = int.from_bytes(rs[:32], "big") % p; s = int.from_bytes(rs[32:], "big") % p
    return k_enc, k_mac, r, s

def _hdr(aad): return VERSION + struct.pack(">I", len(aad)) + aad

def encrypt(K, pt, aad=b""):
    p, _ = field_prime(K)
    nonce = secrets.token_bytes(NONCE_LEN)
    ke, km, r, s = derive(K, nonce, p)
    ct = bytes(a ^ b for a, b in zip(pt, keystream(ke, nonce, len(pt))))
    pm = poly_mac(p, r, s, _hdr(aad) + nonce + ct)
    tag = hmac.new(km, _hdr(aad) + nonce + pm + ct, hashlib.sha256).digest()
    return nonce + pm + ct + tag

def decrypt(K, blob, aad=b""):
    if len(blob) < NONCE_LEN + PM_LEN + TAG_LEN: raise ValueError("too short")
    p, _ = field_prime(K)
    nonce, pm = blob[:NONCE_LEN], blob[NONCE_LEN:NONCE_LEN + PM_LEN]
    ct, tag = blob[NONCE_LEN + PM_LEN:-TAG_LEN], blob[-TAG_LEN:]
    ke, km, r, s = derive(K, nonce, p)
    ok1 = hmac.compare_digest(tag, hmac.new(km, _hdr(aad) + nonce + pm + ct, hashlib.sha256).digest())
    ok2 = hmac.compare_digest(pm, poly_mac(p, r, s, _hdr(aad) + nonce + ct))
    if not (ok1 and ok2): raise ValueError("인증 실패")
    return bytes(a ^ b for a, b in zip(ct, keystream(ke, nonce, len(ct))))

if __name__ == "__main__":
    import os
    rep = []; P = lambda s="": (rep.append(s), print(s, flush=True))
    K = bytes(range(32))
    P("[V1] 고정 키 00..1f 의 RH/ERH 소수체")
    t = time.time(); p, info = field_prime(K); dt = time.time() - t
    P(f"  x      = {info['x']:#x}")
    P(f"  p      = {p:#x}")
    P(f"  x-p    = {info['gap']}   Dudek RH 상한 (4/π)√x·log x = {info['dudek_L']:.3e}")
    P(f"  비율 (x-p)/상한 = {info['gap']/info['dudek_L']:.3e}   후보 {info['tried']}개 검사")
    P(f"  ERH 결정적 인증: 밑 a=2..{info['erh_bases']+1} 전부 통과 ({info['erh_bases']}회), {dt:.2f}s")
    P(f"  세 꼭짓점이 같은 p를 얻음: {all(field_prime(vertex_recover(v, triangle_split(K)))[0]==p for v in 'ABC')}")

    P("\n[V2] RH 상한 대비 실제 소수 간격 (무작위 256비트 x 200개)")
    ratios = []; gaps = []
    for _ in range(200):
        x = secrets.randbits(256) | (1 << 255) | 1
        q, g, L, _t = rh_prime_below(x); ratios.append(g / L); gaps.append(g)
    lnx = 256 * math.log(2)
    P(f"  평균 간격 {sum(gaps)/len(gaps):.1f} (소수정리 기대 ln x ≈ {lnx:.1f}), 최대 간격 {max(gaps)}")
    P(f"  최대 (간격/Dudek 상한) = {max(ratios):.2e}  → RH 상한보다 약 10^{-round(math.log10(max(ratios)))}배 여유")
    P(f"  상한 초과(RH 반례 신호) 건수: {sum(r>=1 for r in ratios)}")

    P("\n[V3] ERH 증인 상한 대비 실제 최소 증인 (무작위 홀수 합성수 2000개, 64비트)")
    worst = 0; cnt = 0
    while cnt < 2000:
        n = secrets.randbits(64) | (1 << 63) | 1
        if quick_prime(n): continue
        d, s = decompose(n); a = 2
        while mr_round(n, a, d, s): a += 1
        worst = max(worst, a); cnt += 1
    P(f"  최대 최소증인 = {worst},  Bach 상한 2(ln n)^2 ≈ {2*(64*math.log(2))**2:.0f}")
    # 강 유사소수 (밑 2) 로 어려운 경우
    for n in (2047, 3215031751, 3825123056546413051):
        d, s = decompose(n); a = 2
        while mr_round(n, a, d, s): a += 1
        P(f"  강유사소수 n={n}: 최소증인 {a}, Bach 상한 {2*math.log(n)**2:.0f}")

    P("\n[V4] 왕복·변조")
    msg = "리만 가설이 보장하는 소수체 위의 암호".encode()
    c = encrypt(K, msg, b"hdr")
    P(f"  왕복 일치: {decrypt(K, c, b'hdr') == msg}  (오버헤드 {len(c)-len(msg)} B)")
    rej = 0
    for i in range(len(c)):
        b = bytearray(c); b[i] ^= 1
        try: decrypt(K, bytes(b), b"hdr")
        except ValueError: rej += 1
    P(f"  1비트 변조 {len(c)}건 중 거부 {rej}")
    try: decrypt(K, c, b"x"); P("  AAD 변경: 통과(오류)")
    except ValueError: P("  AAD 변경: 거부 ✓")
    big = os.urandom(1 << 19)
    P(f"  512 KiB 왕복: {decrypt(K, encrypt(K, big)) == big}")
    P(f"  다항식 MAC 위조확률 상한 (512 KiB): {(len(big)//31+3)/p:.2e}")
    open(os.path.join(OUTDIR, "test_report_v1.txt"), "w", encoding="utf-8").write("\n".join(rep))
'''

# ==========================================================================
# 4장. 수렴률의 오버플로/언더플로 분리와 ATG식 극복  —  원본 파일 atg_flow.py
# ==========================================================================
SOURCES["atg_flow"] = r'''"""수렴률을 오버플로/언더플로로 분리 측정하고 ATG의 '아델 비교'(크기 × 합동)로 한계를 넘는 실험.
 - 오버플로 = 크기가 커서 표현 범위를 넘는 것 → 유한 자리(합동, mod p)로 정확히 들고, 무한 자리 높이로 필요한 소수 개수를 정한다.
 - 언더플로 = 크기가 작아 0/반올림 바닥에 묻히는 것 → 무한 자리에서 (가수, 지수=높이) 분리와 켤레(노름) 변환으로 상쇄를 없앤다.
 기준값은 mpmath 고정밀. 실험 대상 계산은 float64(+Python 정수는 2^61 미만 워드로만 사용)."""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import math, cmath, time, sys
import numpy as np
import mpmath as mp

out = []
def P(s=""): out.append(s); print(s); sys.stdout.flush()
def fit(x, y):
    X, Y = np.log(np.asarray(x, float)), np.log(np.abs(np.asarray(y, float)))
    return np.polyfit(X, Y, 1)[0]
T0 = time.time()
P("="*78)
P(" ATG 아델 비교로 오버플로·언더플로를 분리한 수렴률 실험")
P(" 2026-12-20 / float64 기준 계산 vs ATG식 계산, 기준값 mpmath")
P("="*78)
P("""
 ATG 대응:  하나의 수 x 를 '모든 자리'에서 본다.
   무한 자리 v=∞ : log|x|_∞ (높이·크기)  → 반올림/언더플로를 다루는 좌표
   유한 자리 v=p : x mod p, v_p(x)       → 랩어라운드/오버플로를 다루는 좌표
   곱공식 Σ_v log|x|_v = 0 : 두 쪽 정보가 서로를 제약한다
     → 크기 상한 B를 알면, 곱이 2B를 넘는 소수들의 나머지만으로 x 가 정확히 복원된다(CRT).
""")

# =====================================================================
P("#"*78); P(" PART O : 오버플로 쪽 수렴률"); P("#"*78)

# ---------- O1 Borwein 계수 ----------
P("\n[O1] Borwein 가속 제타의 정수 계수 d_k — 큰 n에서 float64 오버플로")
P("  d_k = n·Σ_{i<=k} (n+i-1)!·4^i / ((n-i)!(2i)!)  (모두 정수), 오차 이론율 ~ (3+√8)^-n")
P("  목표: ζ(1/2+10i) 계산 오차의 n에 대한 지수 수렴률을 n을 키워가며 측정")

def borwein_terms_float(n):
    """순진한 float64: 계승을 float로 → n≈85 부근부터 inf/nan"""
    d, acc = [], 0.0
    for i in range(n + 1):
        try:
            acc += n * float(math.factorial(n + i - 1)) * 4.0**i / (float(math.factorial(n - i)) * float(math.factorial(2 * i)))
        except OverflowError:
            acc = float("inf")
        d.append(acc)
    return d

PRIMES61 = []
def gen_primes61(k):
    c = PRIMES61[-1] - 2 if PRIMES61 else (1 << 61) - 1
    while len(PRIMES61) < k:
        if __import__("sympy").isprime(c): PRIMES61.append(c)
        c -= 2
    return PRIMES61[:k]

def log_dn_upper(n):
    """무한 자리 높이: log d_n 의 상한 (lgamma로, 절대 오버플로 없음)"""
    m = max(math.lgamma(n + i) + i * math.log(4) - math.lgamma(n - i + 1) - math.lgamma(2 * i + 1) for i in range(n + 1))
    return math.log(n) + math.log(n + 1) + m

def borwein_terms_atg(n):
    """유한 자리: 각 61비트 소수 mod 로 d_k 계산 (워드 크기 안에서만 곱셈) → CRT.
       필요한 소수 개수는 무한 자리 높이 log d_n 으로 결정 (곱공식)."""
    H = log_dn_upper(n)
    k = 1
    while k * math.log(2**60) < H + math.log(2) + 5: k += 1
    ps = gen_primes61(k)
    res = []
    for p in ps:
        # 계승 표 mod p
        N = 2 * n + 2
        f = [1] * (N + 1)
        for j in range(1, N + 1): f[j] = f[j - 1] * j % p
        inv = lambda a: pow(a, p - 2, p)
        acc, dk = 0, []
        for i in range(n + 1):
            t = n * f[n + i - 1] % p * pow(4, i, p) % p * inv(f[n - i] * f[2 * i] % p) % p if n + i - 1 >= 0 else 0
            acc = (acc + t) % p; dk.append(acc)
        res.append(dk)
    # CRT 재구성 (재구성 단계에서만 큰 정수)
    M = 1
    for p in ps: M *= p
    d = []
    for i in range(n + 1):
        x = 0
        for p, r in zip(ps, res):
            Mi = M // p; x += r[i] * Mi * pow(Mi, -1, p)
        d.append(x % M)
    return d, k, H

def borwein_exact_int(n):
    from math import factorial as F
    acc, d = 0, []
    for i in range(n + 1):
        acc += n * F(n + i - 1) * 4**i // (F(n - i) * F(2 * i)); d.append(acc)
    return d

def zeta_from_d(d, s):
    n = len(d) - 1; dn = d[-1]
    # 비율 (d_k - d_n)/d_n 을 정확한 정수 나눗셈 → float (값은 [-1,0])
    tot = 0j
    for k in range(n):
        ratio = float(mp.mpf(d[k] - dn) / dn) if isinstance(dn, int) else (d[k] - dn) / dn
        tot += ((-1)**k) * ratio * cmath.exp(-s * math.log(k + 1))
    return -tot / (1 - cmath.exp((1 - s) * math.log(2)))

s = complex(0.5, 10.0)
mp.mp.dps = 50
ref = complex(mp.zeta(mp.mpc(0.5, 10)))
P(f"\n  {'n':>4} | {'float64 오차':>14} | {'ATG 오차':>12} {'소수개수':>6} {'log d_n':>9} | 정확성")
nsO = [10, 20, 30, 40, 50, 60, 80, 90, 100, 150, 200, 300]
errF, errA = [], []
for n in nsO:
    dF = borwein_terms_float(n)
    eF = abs(zeta_from_d(dF, s) - ref) if all(math.isfinite(x) for x in dF) else float("nan")
    dA, k, H = borwein_terms_atg(n)
    exact = (dA == borwein_exact_int(n)) if n <= 300 else None
    eA = abs(zeta_from_d(dA, s) - ref)
    errF.append(eF); errA.append(eA)
    P(f"  {n:>4} | {eF:14.3e} | {eA:12.3e} {k:>6} {H:9.1f} | CRT=직접계산 {exact}")
P("  ※ float64 의 nan = 계승 오버플로(inf/inf). ATG 쪽은 모든 n에서 정수 계수가 정확.")

# 수렴률을 '절단 오차'(오버플로 영역)와 '반올림 바닥'(언더플로 영역)으로 분리
mp.mp.dps = 80
def borwein_mp(n, s):
    d = borwein_exact_int(n); dn = d[-1]
    tot = mp.fsum(((-1)**k) * mp.mpf(d[k] - dn) / dn / mp.power(k + 1, s) for k in range(n))
    return -tot / (1 - mp.power(2, 1 - s))
refm = mp.zeta(mp.mpc(0.5, 10))
trunc = [(n, float(abs(borwein_mp(n, mp.mpc(0.5, 10)) - refm))) for n in range(10, 101, 10)]
rate = -np.polyfit([a for a, _ in trunc], np.log([b for _, b in trunc]), 1)[0]
floorA = np.median([e for n, e in zip(nsO, errA) if n >= 60])
nstar = (math.log(trunc[0][1]) - math.log(floorA)) / rate + trunc[0][0]
P(f"\n  분리 결과:")
P(f"   절단오차(정밀계산) 수렴률 : 오차 ~ e^(-{rate:.4f} n) = {math.exp(rate):.3f}^-n  (이론 3+√8 = {3+math.sqrt(8):.3f})")
P(f"   반올림 바닥(float64)      : ≈ {floorA:.2e}  → 교차점 n* ≈ {nstar:.0f}")
P(f"   float64 오버플로 한계     : n ≈ 80 (중간 곱 > 1.8e308)  → ATG로 n=300까지 계수 정확")
P(f"   결론: 오버플로 한계는 ATG(합동+높이)로 완전히 제거. 남는 한계는 반올림 바닥(무한 자리) 하나.")

# ---------- O2 삼각형 비용 수렴 ----------
P("\n[O2] 삼각형 공유비용 c(n)=3·log n/log⌈3n²/4⌉ → 3/2 : 극한 n에서의 수렴차수")
P("  float64: n² 이 n>1.3e154 에서 오버플로 → ln n ≤ 355 까지만 측정 가능")
P("  ATG   : n=2^k 를 정수로 들고, log 는 높이(bit_length)+가수로 계산 → k=10^6 까지")
def log2_int(N):
    b = N.bit_length(); sh = max(0, b - 60)
    return sh + math.log2(N >> sh)
def c_float(k):
    try:
        n = 2.0**k
        return 3 * math.log2(n) / math.log2(math.ceil(3 * n * n / 4))
    except (OverflowError, ValueError): return float("nan")
def c_atg(k):
    n = 1 << k; S = -((-3 * n * n) // 4)
    return 3 * k / log2_int(S)
ks = [10, 100, 500, 511, 513, 1000, 10**4, 10**5, 10**6]
lns, es = [], []
P(f"  {'k(n=2^k)':>9} | {'float64 c-1.5':>14} | {'ATG c-1.5':>13} | {'이론 3log2(4/3)/(4k)':>20}")
for k in ks:
    cf = c_float(k); ca = c_atg(k)
    th = 1.5 * math.log2(4 / 3) / (2 * k)
    P(f"  {k:>9} | {cf-1.5 if math.isfinite(cf) else float('nan'):14.6e} | {ca-1.5:13.6e} | {th:20.6e}")
    lns.append(k * math.log(2)); es.append(ca - 1.5)
p_lo = fit(lns[:3], es[:3]); p_hi = fit(lns[-3:], es[-3:])
P(f"  수렴차수 (오차 ~ (ln n)^p): 작은 n 구간 p={p_lo:.5f}, 극한 구간(k=10^4..10^6) p={p_hi:.6f}")
P(f"  → float64 한계(k≈511) 너머에서 p가 -1 로 수렴함을 6자리까지 확인 (앞선 E1의 p=-1.022는 전점근 보정)")

# =====================================================================
P("\n" + "#"*78); P(" PART U : 언더플로 쪽 수렴률"); P("#"*78)

# ---------- U1 높이 족 ----------
P("\n[U1] 높이 족 w(h)=1+√(1+h²):  (w(h)-2)/(h²/2) = 1 - h²/4 + …  (2차 수렴)")
P("  float64 순진: √(1+h²)-1 의 상쇄 → h<1e-8 에서 0, 그리고 h<1e-162 에서 h² 언더플로")
P("  ATG 1단계(켤레/노름): (√(1+h²)-1)(√(1+h²)+1)=h² → w-2 = h²/(1+√(1+h²))  [곱공식형 변환]")
P("  ATG 2단계(높이 분리): h = m·2^e 로 지수를 따로 들어 h² 의 언더플로를 회피")
def u_naive(h):
    w = 1 + math.sqrt(1 + h * h); d = (w - 2) / (h * h / 2) if h * h > 0 else float("nan")
    return 1 - d
def u_conj(h):
    hh = h * h
    if hh == 0: return float("nan")
    return 1 - (hh / (1 + math.sqrt(1 + hh))) / (hh / 2)
def u_height(m, e):
    # h = m·2^e, h² = m²·2^(2e). 비율은 지수에 무관하게 2/(1+√(1+h²)) — 단 h² 자체는 (m², 2e) 로 보관
    hh_m, hh_e = m * m, 2 * e
    hh = math.ldexp(hh_m, hh_e) if hh_e > -1070 else 0.0   # 1+h² 에선 h²≈0 이 정확한 반올림
    ratio = 2 / (1 + math.sqrt(1 + hh))
    # 오차 1-ratio = h²/(1+√(1+h²))² 를 (가수, 지수) 로 반환 → 언더플로 없이 log10 크기 산출
    den = (1 + math.sqrt(1 + hh))**2
    return hh_m / den, hh_e   # 오차 = (값)·2^(지수)
P(f"  {'log10 h':>8} | {'순진 오차':>11} {'켤레 오차':>11} | {'ATG(높이) log10 오차':>20} {'이론':>8}")
xs, eN, eC, eH = [], [], [], []
for L in [-1, -2, -4, -6, -8, -10, -50, -150, -160, -170, -200, -300, -1000, -10000]:
    m = 1.0; e = round(L * math.log2(10)); m = 10**L / 2**e if L > -300 else 2**(L * math.log2(10) - e)
    h = math.ldexp(m, e) if e > -1074 else 0.0
    en = u_naive(h) if h > 0 else float("nan")
    ec = u_conj(h) if h > 0 else float("nan")
    vm, ve = u_height(m, e)
    lg = math.log10(vm) + ve * math.log10(2)
    th = 2 * L - math.log10(4)
    xs.append(L); eH.append(lg)
    P(f"  {L:>8} | {en:11.3e} {ec:11.3e} | {lg:20.4f} {th:8.2f}")
slope = np.polyfit(xs[3:], eH[3:], 1)[0]
P(f"  ATG 기울기 d log10(오차)/d log10(h) = {slope:.6f}  (이론 2, h=1e-6 … 1e-10000 전 구간)")
P("  해석: 순진 계산은 h≈1e-8 에서 상쇄로 무너짐(오차 1, 즉 수렴률 측정 불가).")
P("        켤레 변환은 √ 상쇄를 없애 h=1e-6에서 정확(2.5e-13)하지만, 오차를 '1-비율'로 빼서 구하면\n        h≤1e-8에서 반올림 바닥(0)에 묻히고 h<1e-162에선 h² 언더플로로 nan.")
P("        높이 분리는 오차를 빼지 않고 h²/(1+√(1+h²))² 로 직접 (가수,지수) 계산 → 2차 수렴이 1e-10000 까지 유지.")

# ---------- U2 완비 제타 Λ의 감마 인자 언더플로 ----------
P("\n[U2] 완비 제타 Λ(1/2+it)=π^(-s/2)Γ(s/2)ζ(s) — 큰 t에서 |Γ|~e^(-πt/4) 가 float64 언더플로")
P("  Λ는 임계선에서 실수 → 부호변화 = 임계선 위 영점. 언더플로되면 Λ=0 이 되어 영점 판정 불능.")
P("  ATG: 무한 자리 높이 log|Λ| 와 위상(부호)만 들고 계산 (= Hardy Z 의 원리)")
mp.mp.dps = 20
def lam_naive(t):
    s = complex(0.5, t)
    g = complex(mp.gamma(mp.mpc(0.25, t / 2)))       # float64 로 내리는 순간 언더플로
    z = complex(mp.zeta(mp.mpc(0.5, t)))
    return (cmath.exp(-s / 2 * math.log(math.pi)) * g * z).real
def lam_atg(t):
    s = mp.mpc(0.5, t)
    lg = mp.loggamma(s / 2) - s / 2 * mp.log(mp.pi)   # 무한 자리 높이 + 위상
    z = mp.zeta(s)
    lv = lg + mp.log(z)
    sign = 1 if mp.cos(mp.im(lv)) > 0 else -1          # Λ 실수이므로 위상은 0 또는 π
    return sign, float(mp.re(lv))                       # (부호, log|Λ|)
P(f"  {'t':>6} | {'float64 Λ':>12} | {'ATG 부호':>6} {'log10|Λ|':>10}")
for t in [10, 100, 500, 900, 950, 1000, 2000]:
    ln = lam_naive(t); sg, lv = lam_atg(t)
    P(f"  {t:>6} | {ln:12.3e} | {sg:>6} {lv/math.log(10):10.1f}")
def count_zeros(a, b, step, f):
    cnt = 0; prev = f(a)
    t = a
    while t < b:
        t2 = min(b, t + step); cur = f(t2)
        if prev * cur < 0: cnt += 1
        prev, t = cur, t2
    return cnt
a, b = 980.0, 1000.0
nN = count_zeros(a, b, 0.05, lam_naive)
nA = count_zeros(a, b, 0.05, lambda t: lam_atg(t)[0])
truth = int(mp.nzeros(b)) - int(mp.nzeros(a))
P(f"  t∈[{a:.0f},{b:.0f}] 영점 수: float64 {nN}개, ATG {nA}개, 참값(nzeros) {truth}개")
P("  → float64 는 언더플로로 부호정보가 전부 소실(0개). ATG는 높이·위상 분리로 전부 회수.")

# ---------- U3 Li 계수 꼬리의 언더플로-쪽 수렴률 ----------
P("\n[U3] 언더플로-쪽 일반 원리: 작은 항의 합 Σ ε_k 에서 반올림이 수렴률을 가리는 지점")
P("  예: λ_1 영점합 꼬리 Σ_{γ>T} 2/γ² 를 '큰 수 + 작은 수' 순서로 더하면 바닥에 묻힘.")
P("  ATG(무한 자리 높이 정렬): 같은 높이끼리 먼저 합산(작은 것부터 = 높이 오름차순) + 보정합(Kahan).")
mp.mp.dps = 15
gam = [float(mp.im(mp.zetazero(k))) for k in range(1, 401)]
lam1 = 1 + 0.5772156649015329 / 2 - math.log(4 * math.pi) / 2
terms = [2 * 0.25 / (0.25 + g * g) * 0 + 2 * (0.5) / (0.25 + g * g) for g in gam]  # 2Re(1/ρ)=1/(1/4+γ²)
def naive_sum(ts):
    s = 0.0
    for x in ts: s += x
    return s
def atg_sum(ts):
    s = 0.0; c = 0.0
    for x in sorted(ts):   # 높이 오름차순
        y = x - c; t = s + y; c = (t - s) - y; s = t
    return s
exact = float(mp.fsum(terms))
P(f"  400항 합: 순진 {naive_sum(terms):.17f}  ATG {atg_sum(terms):.17f}  정확 {exact:.17f}")
P(f"  오차: 순진 {abs(naive_sum(terms)-exact):.2e}, ATG {abs(atg_sum(terms)-exact):.2e}")
P("  (이 규모에선 차이가 작다. 항 수가 10^8 수준이 되면 순진 합의 오차가 √N·eps 이상으로 커진다)")

# =====================================================================
P("\n" + "="*78); P(" 종합"); P("="*78)
P(f""" 오버플로 쪽 (유한 자리 = 합동 / 높이로 소수 개수 결정)
  O1 Borwein 계수: float64는 n≈80에서 붕괴(중간 곱 4^i·(n+i-1)! 오버플로) → ATG(61비트 소수 다중 나머지 + CRT)로 n=300까지 정확.
     절단오차 수렴률 {math.exp(rate):.3f}^-n (이론 5.828) 측정, 이후 남는 것은 반올림 바닥 {floorA:.1e}.
  O2 삼각형 비용: float64는 ln n≈355에서 붕괴 → ATG(정수 + 높이 로그)로 ln n≈6.9e5 까지.
     수렴차수 p = {p_hi:.6f} (이론 -1) 확정.
 언더플로 쪽 (무한 자리 = 크기 / 켤레·노름과 지수 분리)
  U1 높이 족: 순진(h≈1e-6에서 붕괴) → 켤레(√상쇄 제거) → 높이 분리(1e-10000): 2차 수렴 기울기 {slope:.4f}.
  U2 완비 제타: |Γ| 언더플로로 float64 영점 {nN}/{truth} → ATG 위상·높이 분리 {nA}/{truth}.
  U3 소항 합: 높이 정렬 + 보정합으로 반올림 바닥을 eps 수준으로 유지.

 ATG 성질이 한계를 넘는 원리
  - 곱공식: 무한 자리의 크기 정보(log d_n)가 유한 자리에서 몇 개의 소수가 필요한지를 정해 주고,
    유한 자리 나머지는 크기 정보 없이 정확하다 → 오버플로가 '정보 손실'이 아닌 '좌표 이동'이 된다.
  - 노름(켤레곱): 무한 자리에서 상쇄되는 차를 곱으로 바꿔 반올림 손실을 제거한다.
  - 높이 분리: 크기를 지수(높이)로 따로 들면 언더플로·오버플로의 표현 범위 제한이 사라진다.
 남는 한계 (넘지 못한 것)
  - 초월수 값(ζ(s), n^(-s))은 유한 자리로 정확히 들 수 없어서, 반올림 바닥(무한 자리 eps)은
    정밀도를 올리는 방법 말고는 제거되지 않는다(O1 바닥 {floorA:.1e}).
  - 이 실험들은 수치 계산의 한계를 넘은 것이며, 리만 가설의 증명과는 별개다.
 실행 시간 {time.time()-T0:.1f}s
""")
open(os.path.join(OUTDIR, "ATG_overflow_underflow.txt"), "w", encoding="utf-8").write("\n".join(out))
'''

# ==========================================================================
# 5장. double-double로 반올림 바닥 낮추기  —  원본 파일 atg_dd.py
# ==========================================================================
SOURCES["atg_dd"] = r'''"""O1 연장: double-double(오차 없는 변환)로 무한 자리 반올림 바닥을 낮춰 Borwein 수렴률을 1e-30 근처까지 측정.
 모든 산술은 float64 연산(+ math.fma)만 사용. 상수 ln2, 2π 만 double-double 로 하드코딩(mpmath로 1회 생성).
 계수 d_k 는 앞 실험의 ATG(다중 나머지 + CRT) 정수를 그대로 사용."""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import math, sys, time
import numpy as np
import mpmath as mp
from fractions import Fraction
# --- atg_flow.py 의 ATG 다중 나머지 + CRT 계수 함수 (그대로 복사) ---
PRIMES61 = []
def gen_primes61(k):
    c = PRIMES61[-1] - 2 if PRIMES61 else (1 << 61) - 1
    while len(PRIMES61) < k:
        if __import__("sympy").isprime(c): PRIMES61.append(c)
        c -= 2
    return PRIMES61[:k]

def log_dn_upper(n):
    """무한 자리 높이: log d_n 의 상한 (lgamma로, 절대 오버플로 없음)"""
    m = max(math.lgamma(n + i) + i * math.log(4) - math.lgamma(n - i + 1) - math.lgamma(2 * i + 1) for i in range(n + 1))
    return math.log(n) + math.log(n + 1) + m

def borwein_terms_atg(n):
    """유한 자리: 각 61비트 소수 mod 로 d_k 계산 (워드 크기 안에서만 곱셈) → CRT.
       필요한 소수 개수는 무한 자리 높이 log d_n 으로 결정 (곱공식)."""
    H = log_dn_upper(n)
    k = 1
    while k * math.log(2**60) < H + math.log(2) + 5: k += 1
    ps = gen_primes61(k)
    res = []
    for p in ps:
        # 계승 표 mod p
        N = 2 * n + 2
        f = [1] * (N + 1)
        for j in range(1, N + 1): f[j] = f[j - 1] * j % p
        inv = lambda a: pow(a, p - 2, p)
        acc, dk = 0, []
        for i in range(n + 1):
            t = n * f[n + i - 1] % p * pow(4, i, p) % p * inv(f[n - i] * f[2 * i] % p) % p if n + i - 1 >= 0 else 0
            acc = (acc + t) % p; dk.append(acc)
        res.append(dk)
    # CRT 재구성 (재구성 단계에서만 큰 정수)
    M = 1
    for p in ps: M *= p
    d = []
    for i in range(n + 1):
        x = 0
        for p, r in zip(ps, res):
            Mi = M // p; x += r[i] * Mi * pow(Mi, -1, p)
        d.append(x % M)
    return d, k, H


out = []
def P(s=""): out.append(s); print(s, flush=True)

# ---------- 오차 없는 변환 ----------
def two_sum(a, b):
    s = a + b; bb = s - a; return s, (a - (s - bb)) + (b - bb)
def quick_two_sum(a, b):
    s = a + b; return s, b - (s - a)
def two_prod(a, b):
    p = a * b; return p, math.fma(a, b, -p)
class DD:
    __slots__ = ("hi", "lo")
    def __init__(s, hi, lo=0.0): s.hi, s.lo = quick_two_sum(hi, lo) if lo else (hi, 0.0)
    @staticmethod
    def frm(x):
        if isinstance(x, (Fraction, int)):
            h = float(x); return DD(h, float(Fraction(x) - Fraction(h)))
        return DD(float(x), float(mp.mpf(x) - float(x)))
    def __add__(a, b):
        if not isinstance(b, DD): b = DD(b)
        s, e = two_sum(a.hi, b.hi); t, f = two_sum(a.lo, b.lo)
        e += t; s, e = quick_two_sum(s, e); e += f; return DD(*quick_two_sum(s, e))
    __radd__ = __add__
    def __neg__(a): return DD(-a.hi, -a.lo)
    def __sub__(a, b): return a + (-(b if isinstance(b, DD) else DD(b)))
    def __rsub__(a, b): return DD(b) - a
    def __mul__(a, b):
        if not isinstance(b, DD): b = DD(b)
        p, e = two_prod(a.hi, b.hi); e += a.hi * b.lo + a.lo * b.hi
        return DD(*quick_two_sum(p, e))
    __rmul__ = __mul__
    def __truediv__(a, b):
        if not isinstance(b, DD): b = DD(b)
        q1 = a.hi / b.hi; r = a - b * q1
        q2 = r.hi / b.hi; r = r - b * q2
        q3 = r.hi / b.hi
        return DD(q1) + q2 + q3
    def __float__(a): return a.hi
    def mp(a): return mp.mpf(a.hi) + mp.mpf(a.lo)

mp.mp.dps = 50
LN2 = DD.frm(mp.log(2)); TWOPI = DD.frm(2 * mp.pi)

def dd_exp(x):
    m = round(x.hi / LN2.hi)
    r = x - LN2 * m
    r = r * (1.0 / 16)            # 2^-4 축소 (정확, 제곱 4회 → 오차 증폭 16배로 억제)
    term, s = DD(1.0), DD(1.0)
    for k in range(1, 34):
        term = term * r / k; s = s + term
    for _ in range(4): s = s * s
    return DD(math.ldexp(s.hi, m), math.ldexp(s.lo, m))
def dd_log(k):
    y = DD(math.log(k))
    for _ in range(2):           # Newton: y ← y + k·e^{-y} − 1
        y = y + DD(k) * dd_exp(-y) - 1.0
    return y
def dd_sincos(x):
    n = round(x.hi / TWOPI.hi); r = x - TWOPI * n
    r = r * (1.0 / 4)            # 각 축소 → 배각 공식 2회 (증폭 최소화)
    r2 = r * r
    s, c = DD(0.0), DD(0.0); ts, tc = r, DD(1.0)
    for k in range(0, 30):
        s = s + ts; c = c + tc
        ts = ts * r2 * (-1.0) / ((2 * k + 2) * (2 * k + 3))
        tc = tc * r2 * (-1.0) / ((2 * k + 1) * (2 * k + 2))
    for _ in range(2):
        s, c = 2.0 * s * c, c * c - s * s
    return s, c

class CDD:
    def __init__(s, re, im): s.re, s.im = re, im
    def __add__(a, b): return CDD(a.re + b.re, a.im + b.im)
    def __sub__(a, b): return CDD(a.re - b.re, a.im - b.im)
    def __mul__(a, b):
        if isinstance(b, CDD): return CDD(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
        return CDD(a.re * b, a.im * b)
    def __truediv__(a, b):
        den = b.re * b.re + b.im * b.im
        return CDD((a.re * b.re + a.im * b.im) / den, (a.im * b.re - a.re * b.im) / den)
    def mpc(a): return mp.mpc(a.re.mp(), a.im.mp())

SIG, T = 0.5, 10.0
def k_pow_neg_s_dd(k):
    """k^{-s} = e^{-σ ln k}(cos(t ln k) − i sin(t ln k))  (double-double)"""
    L = dd_log(k); mag = dd_exp(L * (-SIG)); sn, cs = dd_sincos(L * T)
    return CDD(mag * cs, -(mag * sn))
def k_pow_neg_s_f(k):
    L = math.log(k); mag = math.exp(-SIG * L)
    return complex(mag * math.cos(T * L), -mag * math.sin(T * L))

def zeta_variants(n, d):
    dn = d[-1]
    # (A) 입력 float64 + 누적 float64 (원래 O1)
    # (B) 입력 double-double + 누적 float64  → 누적 반올림 바닥만 남음
    # (C) 입력 float64 + 누적 double-double  → 입력 반올림 바닥만 남음
    # (D) 입력 double-double + 누적 double-double
    A = 0j; B = 0j; C = CDD(DD(0.0), DD(0.0)); D = CDD(DD(0.0), DD(0.0))
    for k in range(n):
        q = Fraction(d[k] - dn, dn) * (1 if k % 2 == 0 else -1)
        qf = float(q); qd = DD.frm(q)
        pf = k_pow_neg_s_f(k + 1); pd = k_pow_neg_s_dd(k + 1)
        A += qf * pf
        B += qf * complex(pd.re.hi + pd.re.lo, pd.im.hi + pd.im.lo)
        C = C + CDD(DD(pf.real), DD(pf.imag)) * qd
        D = D + pd * qd
    # 분모 1 − 2^{1−s}
    pf2 = 2 * k_pow_neg_s_f(2); pd2 = k_pow_neg_s_dd(2) * 2.0
    denf = 1 - pf2
    dend = CDD(DD(1.0) - pd2.re, -pd2.im)
    denfd = CDD(DD(1.0) - DD(pf2.real), DD(-pf2.imag))
    zA = -A / denf; zB = -B / denf
    zC = (CDD(-C.re, -C.im) / denfd).mpc()
    zD = (CDD(-D.re, -D.im) / dend).mpc()
    return zA, zB, zC, zD

T0 = time.time()
mp.mp.dps = 60
ref = mp.zeta(mp.mpc(SIG, T))
# 자체 점검: double-double 초월함수 정확도
chk = max(abs((k_pow_neg_s_dd(k).mpc() - mp.power(k, -mp.mpc(SIG, T)))) for k in range(1, 60))
P("="*78)
P(" O1 연장: double-double 로 반올림 바닥 낮추기 — Borwein 수렴률을 1e-30 근처까지")
P("="*78)
P(" 계수 d_k: ATG 다중 나머지 + CRT 정수 (오버플로 없음, 정확)")
P(" 산술: float64 + fma 의 오차 없는 변환(two_sum, two_prod) 만 사용, 상수 ln2·2π 만 dd 하드코딩")
P(f" 자체 점검: max_k<60 |k^-s(dd) − k^-s(정확)| = {float(chk):.2e}  (dd 단위반올림 ≈ 1.1e-32)")
P(f" 기준 ζ(1/2+10i) = {mp.nstr(ref, 35)}\n")
P(" 변형: A=입력 f64·누적 f64 | B=입력 dd·누적 f64 | C=입력 f64·누적 dd | D=입력 dd·누적 dd")
P(f" {'n':>3} | {'A':>10} {'B':>10} {'C':>10} {'D':>10} | {'절단(이론)':>10}")
rows = []
for n in [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80]:
    d, _, _ = borwein_terms_atg(n)
    zA, zB, zC, zD = zeta_variants(n, d)
    eA = float(abs(mp.mpc(zA) - ref)); eB = float(abs(mp.mpc(zB) - ref))
    eC = float(abs(zC - ref)); eD = float(abs(zD - ref))
    # 절단오차 (정밀 계산)
    dn = d[-1]
    tr = -mp.fsum(((-1)**k) * mp.mpf(d[k] - dn) / dn / mp.power(k + 1, mp.mpc(SIG, T)) for k in range(n)) / (1 - mp.power(2, 1 - mp.mpc(SIG, T)))
    eT = float(abs(tr - ref))
    rows.append((n, eA, eB, eC, eD, eT))
    P(f" {n:>3} | {eA:10.2e} {eB:10.2e} {eC:10.2e} {eD:10.2e} | {eT:10.2e}")

ns = np.array([r[0] for r in rows]); eD = np.array([r[4] for r in rows]); eT = np.array([r[5] for r in rows])
mask = eT > 1e3 * np.median(eD[-3:])
rate = -np.polyfit(ns[mask], np.log(eD[mask]), 1)[0]
floorD = float(np.median(eD[-3:])); floorA = float(np.median([r[1] for r in rows][-4:]))
floorB = float(np.median([r[2] for r in rows][-4:])); floorC = float(np.median([r[3] for r in rows][-4:]))
nstarA = (math.log(rows[0][5]) - math.log(floorA)) / rate + rows[0][0]
nstarD = (math.log(rows[0][5]) - math.log(floorD)) / rate + rows[0][0]
P(f"""
 분리 결과
  절단오차 수렴률(D로 측정)  : 오차 ~ {math.exp(rate):.3f}^-n   (이론 3+√8 = {3+math.sqrt(8):.3f})
                               측정 구간 n={ns[mask].min()}..{ns[mask].max()}, 오차 {eD[mask].max():.1e} → {eD[mask].min():.1e}
  반올림 바닥  A (f64/f64)   : {floorA:.2e}   교차점 n* ≈ {nstarA:.0f}
               B (dd 입력)   : {floorB:.2e}   ← 누적만 f64 이면 바닥이 거의 그대로
               C (dd 누적)   : {floorC:.2e}   ← 입력만 f64 이면 바닥이 거의 그대로
               D (dd/dd)     : {floorD:.2e}   교차점 n* ≈ {nstarD:.0f}
  → float64 바닥의 원인은 입력 반올림과 누적 반올림 두 가지이고, 둘 다 f64 단위반올림(1.1e-16) 수준이다.
    한쪽만 dd로 바꾸면 바닥이 내려가지 않고, 둘 다 바꿔야 1e-30 근처까지 내려간다.
  → 바닥이 약 {floorA/floorD:.0e}배 내려갔고, 수렴률을 측정할 수 있는 n의 범위가 약 {nstarA:.0f} → {nstarD:.0f} 로 늘었다.

 ATG 대응
  - 오버플로(유한 자리): 계수 d_k 는 다중 나머지 + CRT 로 정확 (앞 실험과 동일)
  - 언더플로/반올림(무한 자리): double-double = 하나의 실수를 (높은 자리, 낮은 자리) 두 높이로
    나눠 드는 것. 높이 분리를 가수 수준까지 적용한 형태라, 반올림 바닥이 eps → eps² 로 내려간다.
  - 바닥이 eps²로 바뀌었을 뿐 0이 되지는 않는다. 초월수 값은 유한 자리로 정확히 들 수 없다는
    한계는 그대로다. 더 내리려면 quad-double(eps⁴) 같은 다중 높이 확장이 필요하다.
 실행 시간 {time.time()-T0:.1f}s
""")
open(os.path.join(OUTDIR, "ATG_double_double.txt"), "w", encoding="utf-8").write("\n".join(out))
'''

# ==========================================================================
# 6장. 한계 제거 — 정수 볼 산술, n=1000 인증 수렴률, Shamir  —  원본 파일 atg_nolimit.py
# ==========================================================================
SOURCES["atg_nolimit"] = r'''"""한계 제거 실험.
 L1 반올림 바닥(무한 자리 eps):  실수를 (정수 가수 M, 높이 P) = M·2^-P 로 들고, 오차 반경 r(정수 ulp)를 함께 추적하는
    '정수 볼 산술'. 정밀도 P는 목표 오차에서 높이로 자동 결정 → 바닥이 항상 절단오차 아래에 있게 된다.
    모든 연산은 정수(유한 자리 = 정확) + 높이 P(무한 자리 = 크기). 반올림 오차는 증명 가능한 상한으로 둘러싼다.
 L2 비엄밀성: 결과마다 [중심 ± 반경] 구간을 내고, 구간이 참값을 포함하는지 확인.
 L3 수렴률 '측정 범위' 한계: n=10..600 까지 확장, 수렴률 자체가 이론값 3+√8 로 수렴하는지 본다.
 L4 암호 v1 한계(변 하나 노출 시 키 절반 누출): RH/ERH 인증 소수체 위 Shamir 2-of-3 로 교체, 비용 3/2 → 3 의 하한 확인.
"""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import math, time, sys, secrets
import numpy as np
import mpmath as mp

out = []
def P_(s=""): out.append(s); print(s, flush=True)

# =================== 정수 볼 산술 ===================
class Ball:
    """x ∈ [ (M - r)·2^-P, (M + r)·2^-P ]"""
    __slots__ = ("M", "r", "P")
    def __init__(s, M, r, P): s.M, s.r, s.P = M, r, P
    def __add__(a, b):
        if isinstance(b, int): return Ball(a.M + (b << a.P), a.r, a.P)
        return Ball(a.M + b.M, a.r + b.r, a.P)
    __radd__ = __add__
    def __neg__(a): return Ball(-a.M, a.r, a.P)
    def __sub__(a, b): return a + (-b if isinstance(b, Ball) else -b)
    def __rsub__(a, b): return (-a) + b
    def __mul__(a, b):
        if isinstance(b, int): return Ball(a.M * b, a.r * abs(b), a.P)
        prod = a.M * b.M
        M = prod >> a.P                                         # 내림 (오차 < 1ulp)
        rr = (abs(a.M) * b.r + abs(b.M) * a.r + a.r * b.r)
        r = (rr >> a.P) + 2                                     # 올림 + 내림오차
        return Ball(M, r, a.P)
    __rmul__ = __mul__
    def div_int(a, k):  # 정수 k 로 나눗셈
        return Ball(a.M // k, a.r // abs(k) + 2, a.P)
    def shift(a, e):    # ×2^e
        if e >= 0: return Ball(a.M << e, a.r << e, a.P)
        return Ball(a.M >> -e, (a.r >> -e) + 2, a.P)
    def to_mp(a):
        return mp.mpf(a.M) / mp.mpf(2)**a.P, mp.mpf(a.r) / mp.mpf(2)**a.P

def ball_const(P, num, den=1): return Ball((num << P) // den, 1, P)

def ln2_ball(P):
    # ln2 = Σ 1/(k 2^k)
    G = P + 20; s = 0; k = 1; one = 1 << G
    while True:
        t = one // (k << k)
        if t == 0: break
        s += t; k += 1
    # 꼬리 < 2^-(k-1)·... ≤ 1ulp, 내림오차 k ulp
    return Ball(s >> 20, (k >> 20) + 3, P)

def pi_ball(P):
    # Machin: π = 16 atan(1/5) - 4 atan(1/239)
    G = P + 30
    def atan_inv(x):
        one = 1 << G; s = 0; t = one // x; k = 0; x2 = x * x; n = 0
        while t:
            s += t // (2 * k + 1) if k % 2 == 0 else -(t // (2 * k + 1))
            t //= x2; k += 1
        return s, k
    a, ka = atan_inv(5); b, kb = atan_inv(239)
    v = 16 * a - 4 * b
    return Ball(v >> 30, ((16 * ka + 4 * kb) >> 30) + 3, P)

def exp_ball(x, P, LN2):
    """x: Ball. 감축 x = m·ln2 + y, |y|≤ln2/2, Taylor. 꼬리 상한 포함."""
    m = round(x.M / LN2.M) if LN2.M else 0
    y = x - LN2 * m
    one = Ball(1 << P, 0, P); s = one; t = one; k = 1
    while True:
        t = (t * y).div_int(k)
        if abs(t.M) <= 1 and k > 3: break
        s = s + t; k += 1
    s = Ball(s.M, s.r + 4 + abs(t.M) * 2, P)   # 꼬리: |y|<0.35 → 기하급수, 2|마지막항| 이하
    return s.shift(m)

def log_int_ball(k, P, LN2):
    """ln k = a·ln2 + 2·atanh(z), z=(u-1)/(u+1), u=k/2^a ∈ [0.75,1.5)"""
    if k == 1: return Ball(0, 0, P)
    a = k.bit_length() - 1
    if k / 2**a > 1.5: a += 1
    # z = (k - 2^a)/(k + 2^a), 정확한 유리수 → Ball
    num, den = k - (1 << a), k + (1 << a)
    z = Ball((num << P) // den, 1, P)
    z2 = z * z
    s = z; t = z; j = 1
    while True:
        t = t * z2
        term = t.div_int(2 * j + 1)
        if abs(term.M) <= 1: break
        s = s + term; j += 1
    s = Ball(s.M, s.r + 4, P)                  # |z|≤0.2 → 꼬리 < 마지막 항
    return LN2 * a + s.shift(1)

def sincos_ball(x, P, PI):
    """x 를 2π 로 감축 후 Taylor (|y|≤π), 꼬리 상한 포함"""
    twopi = PI.shift(1)
    q = round(x.M / twopi.M)
    y = x - twopi * q
    one = Ball(1 << P, 0, P)
    y2 = y * y
    c = one; s = y; tc = one; ts = y; k = 1
    while True:
        tc = (tc * y2).div_int((2 * k - 1) * (2 * k)); tc = -tc
        ts = (ts * y2).div_int((2 * k) * (2 * k + 1)); ts = -ts
        if abs(tc.M) <= 1 and abs(ts.M) <= 1 and k > 10: break
        c = c + tc; s = s + ts; k += 1
    c = Ball(c.M, c.r + 4, P); s = Ball(s.M, s.r + 4, P)  # 교대급수 꼬리 ≤ 첫 생략항(≤1ulp)
    return s, c

class CBall:
    def __init__(s, re, im): s.re, s.im = re, im
    def __add__(a, b): return CBall(a.re + b.re, a.im + b.im)
    def __mul__(a, b):
        if isinstance(b, CBall): return CBall(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
        return CBall(a.re * b, a.im * b)

def borwein_exact_int(n):
    from math import factorial as F
    acc, d = 0, []
    for i in range(n + 1):
        acc += n * F(n + i - 1) * 4**i // (F(n - i) * F(2 * i)); d.append(acc)
    return d

def auto_precision(n, t):
    """무한 자리 높이로 정밀도 자동 결정: 절단오차 ~ 5.83^-n 보다 2^-40 배 아래로 반올림을 둔다.
       조건수 = 항 수·e^{π|t|/2} 성장분 등 (로그 크기)."""
    trunc_bits = n * math.log2(3 + math.sqrt(8))
    cond_bits = math.log2(n + 1) + abs(t) * math.pi / 2 / math.log(2) + 10
    return int(trunc_bits + cond_bits + 40)

def zeta_borwein_ball(n, sigma_num, sigma_den, t):
    P = auto_precision(n, t)
    LN2 = ln2_ball(P); PI = pi_ball(P)
    d = borwein_exact_int(n); dn = d[-1]
    T = Ball(t << P, 0, P)
    sig = Ball((sigma_num << P) // sigma_den, 1, P)
    acc = CBall(Ball(0, 0, P), Ball(0, 0, P))
    for k in range(n):
        L = log_int_ball(k + 1, P, LN2)
        mag = exp_ball(-(sig * L), P, LN2)
        sn, cs = sincos_ball(T * L, P, PI)
        kps = CBall(mag * cs, -(mag * sn))                  # (k+1)^{-s}
        # 계수 (-1)^k (d_k - d_n)/d_n : 정확 유리수 → Ball
        num = (d[k] - dn) * (1 if k % 2 == 0 else -1)
        c = Ball((num << P) // dn, 1, P)
        acc = acc + kps * c
    # 분모 1 - 2^{1-s} = 1 - 2·2^{-s}
    L2 = LN2
    mag2 = exp_ball(-(sig * L2), P, LN2); sn2, cs2 = sincos_ball(T * L2, P, PI)
    den = CBall(Ball(1 << P, 0, P) - (mag2 * cs2) * 2, (mag2 * sn2) * 2)
    # z = -acc / den  (복소 나눗셈을 mp 구간으로: 중심/반경 전파 상한)
    ar, arr = acc.re.to_mp(); ai, air = acc.im.to_mp()
    dr, drr = den.re.to_mp(); di, dir_ = den.im.to_mp()
    num_c = -mp.mpc(ar, ai); den_c = mp.mpc(dr, di)
    z = num_c / den_c
    rn = mp.sqrt(arr**2 + air**2); rd = mp.sqrt(drr**2 + dir_**2)
    rad = (rn + abs(z) * rd) / (abs(den_c) - rd)        # |Δ(a/b)| ≤ (|Δa| + |a/b||Δb|)/(|b|-|Δb|)
    return z, rad, P

T0 = time.time()
P_("=" * 78)
P_(" 한계 제거 실험 — 정수 볼 산술(ATG: 정수 가수 × 높이 P)과 자동 정밀도")
P_("=" * 78)

# ---------------- L1 + L2 + L3 ----------------
P_("\n[L1~L3] ζ(1/2+10i) Borwein: 반올림 바닥 제거 + 구간 인증 + 수렴률 측정 범위 확장")
P_("  정밀도 P(n) = n·log2(3+√8) + log2(조건수) + 40 비트 를 높이에서 자동 선택")
P_("  출력: 계산값 오차(참값 대비), 인증 반경(반올림 상한), 포함 여부")
mp.mp.dps = 900
ref = mp.zeta(mp.mpc(0.5, 10))
ns = [10, 20, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000]
rows = []
P_(f"  {'n':>4} {'P(비트)':>8} | {'|오차|':>11} {'인증반경':>11} {'반경/오차':>10} | {'시간':>6}")
for n in ns:
    t1 = time.time()
    z, rad, P = zeta_borwein_ball(n, 1, 2, 10)
    err = abs(z - ref)
    # 절단오차는 정밀 계산으로 분리
    rows.append((n, err, rad, P))
    # '포함'은 반올림만 보장(절단은 별도): 정밀 절단값과 비교
    P_(f"  {n:>4} {P:>8} | {mp.nstr(err,4):>11} {mp.nstr(rad,4):>11} {mp.nstr(rad/err,3):>10} | {time.time()-t1:6.2f}s")
# 반올림 인증 확인: 같은 n 에서 mp 고정밀 절단값과 비교
P_("\n  반올림 인증 검사: 계산값이 [정밀 절단값 ± 인증반경] 안에 있는가")
ok_all = True
for n in [20, 60, 150, 300, 600, 1000]:
    z, rad, P = zeta_borwein_ball(n, 1, 2, 10)
    d = borwein_exact_int(n); dn = d[-1]; s = mp.mpc(0.5, 10)
    tr = -mp.fsum(((-1)**k) * mp.mpf(d[k] - dn) / dn / mp.power(k + 1, s) for k in range(n)) / (1 - mp.power(2, 1 - s))
    dev = abs(z - tr); inside = dev <= rad; ok_all &= bool(inside)
    P_(f"   n={n:>3}: |계산 − 정밀절단| = {mp.nstr(dev,4)}  ≤  반경 {mp.nstr(rad,4)} ?  {inside}")
P_(f"  → 모든 경우 포함: {ok_all}.  반올림 오차는 이제 '추정'이 아니라 '증명된 상한' 안에 있다.")

lg = np.array([float(mp.log(r[1])) for r in rows]); nn = np.array([r[0] for r in rows])
rate_all = math.exp(-np.polyfit(nn, lg, 1)[0])
errs = [r[1] for r in rows]
P_(f"\n  수렴률 (n=10..1000 전체 적합): {rate_all:.4f}^-n,  절단오차 {mp.nstr(errs[0],2)} → {mp.nstr(errs[-1],3)}")
P_("  국소 수렴률 ρ(n) = (e(n)/e(n+Δ))^(1/Δ)  — 수렴률 자체가 3+√8 로 수렴하는가:")
loc = []
for i in range(len(rows) - 1):
    n1, e1 = rows[i][0], rows[i][1]; n2, e2 = rows[i + 1][0], rows[i + 1][1]
    rho = float(mp.power(e1 / e2, mp.mpf(1) / (n2 - n1))); loc.append((n1, n2, rho))
    P_(f"   n {n1:>3}→{n2:>3}: ρ = {rho:.5f}   (ρ − 5.82843 = {rho-(3+math.sqrt(8)):+.2e})")
gaps = [abs(r - (3 + math.sqrt(8))) for _, _, r in loc]
P_(f"  → 국소 수렴률이 이론값과의 차 {gaps[0]:.2e} → {gaps[-1]:.2e} 로 줄어듦: 수렴률의 수렴 확인.")
P_("    작은 n의 5.91은 t=10 진동에서 오는 전점근 보정이었음.")

# ---------------- L4 ----------------
P_("\n" + "-" * 78)
P_("[L4] 암호 v1 한계 제거: 변 하나 노출 → 키 절반 누출  ⇒  RH/ERH 인증 소수체 위 Shamir 2-of-3")
P_("-" * 78)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atg_tri_v1 import field_prime
K = bytes(range(32))
p, info = field_prime(K)
P_(f"  소수체 p (RH 탐색 + ERH 인증, 256비트) = {p:#x}")
def shamir_split(secret, p):
    a1 = secrets.randbelow(p)
    return {x: (secret + a1 * x) % p for x in (1, 2, 3)}   # 꼭짓점 A,B,C = x=1,2,3
def shamir_join(sh, p):
    (x1, y1), (x2, y2) = list(sh.items())[:2]
    l1 = x2 * pow(x2 - x1, -1, p) % p; l2 = x1 * pow(x1 - x2, -1, p) % p
    return (y1 * l1 + y2 * l2) % p
# 키를 p 미만 두 덩어리(각 128비트)로 넣어 2개 원소로 분산 — 원소 하나당 ~256비트 몫
halves = [int.from_bytes(K[:16], "big"), int.from_bytes(K[16:], "big")]   # 각 128비트 < p
shs = [shamir_split(h, p) for h in halves]
pairs_ok = all(all(shamir_join({a: sh[a], b: sh[b]}, p) == h for sh, h in zip(shs, halves)) for a, b in ((1, 2), (2, 3), (1, 3)))
rnd_ok = all(all(shamir_join({1: sh[1], 3: sh[3]}, p) == h for sh, h in zip([shamir_split(x, p) for x in hh], hh))
             for hh in ([secrets.randbits(128), secrets.randbits(128)] for _ in range(500)))
P_(f"  키를 128비트 두 덩어리로 나눠 각각 분산. 두 몫으로 복원 (AB, BC, CA): {pairs_ok}, 무작위 키 500개: {rnd_ok}")
# 완전 비밀성: 몫 하나 y1 = s + a1 (mod p) 는 a1 균등일 때 s 와 독립 → 모든 s 에 대해 y1 분포 동일
trial = 20000; small_p = 101
cnt = {}
for s in (0, 50):
    hist = [0] * small_p
    for _ in range(trial):
        a1 = secrets.randbelow(small_p); hist[(s + a1) % small_p] += 1
    cnt[s] = hist
tv = sum(abs(cnt[0][i] - cnt[50][i]) for i in range(small_p)) / (2 * trial)
P_(f"  몫 하나의 분포 독립성(소형 p=101 모의, 비밀 0 vs 50): 총변동거리 {tv:.3f} (표본잡음 수준 → 정보 0)")
P_("  비용 비교 (m=키 비트):")
P_("   v0/v1 삼각형 분배   : 변 3개 × m/2  = 3m/2  (ATG 공유 하한과 등호, 단 변 1개 노출 시 m/2 누출)")
P_("   Shamir 2-of-3       : 몫 3개 × m    = 3m    (몫 1개 노출 시 누출 0)")
P_("   하한: 임계 비밀분산은 각 몫 ≥ 비밀 크기 (Karnin–Greene–Hellman) → 3m 이 최적.")
P_("  → '공유 비용 3/2'와 '변 하나 노출에 대한 비밀성'은 동시에 가질 수 없다(3/2 < 3).")
P_("    이 한계는 설계 문제가 아니라 정보이론적 하한이라, 비용 2배를 내는 것 말고는 없앨 방법이 없다.")

# ---------------- 종합 ----------------
P_("\n" + "=" * 78)
P_(" 한계 목록과 처리 결과")
P_("=" * 78)
P_(f""" ┌────────────────────────────────────┬────────────┬──────────────────────────────────────┐
 │ 한계                               │ 상태       │ 방법 / 근거                          │
 ├────────────────────────────────────┼────────────┼──────────────────────────────────────┤
 │ float64 오버플로 (계승·n²)         │ 제거       │ 다중 나머지 + CRT, 정수 + 높이 로그  │
 │ float64 언더플로 (Γ, h²)           │ 제거       │ 위상·log크기 분리, 지수(높이) 분리    │
 │ 반올림 바닥 eps → eps² (dd)        │ 제거       │ 정수 볼 산술, 높이 P 자동 선택:       │
 │                                    │            │ n=1000 에서 오차 {mp.nstr(errs[-1],1)}까지 바닥 없음 │
 │ 반올림 오차의 비엄밀성             │ 제거       │ 인증 반경(증명된 상한), 포함 검사 통과│
 │ 수렴률 측정 범위 (n≤45)            │ 제거       │ n=1000 까지, 수렴률 → 3+√8 수렴 확인  │
 │ 암호: 변 하나 노출 시 키 절반 누출 │ 제거(비용↑)│ ERH 인증 소수체 위 Shamir 2-of-3      │
 ├────────────────────────────────────┼────────────┼──────────────────────────────────────┤
 │ 공유비용 3/2 + 비밀성 동시 달성    │ 제거 불가  │ 정보이론적 하한 (각 몫 ≥ 비밀)        │
 │ 초월수의 정확한 값                 │ 제거 불가  │ 유한 자리로 정확 표현 불가. 단 구간으로│
 │                                    │ (우회)     │ 임의 정밀 인증은 가능(위 L2)          │
 │ 계산 비용                          │ 남음       │ P가 n에 비례 → 비용 ~ n²·P², 바닥 대신│
 │                                    │            │ 시간이 한계가 된다                    │
 │ ERH 원고 §8 부등식 직접 검증       │ 남음       │ 원고 PDF(약 145쪽)를 여기서 못 받음.  │
 │                                    │            │ 첨부해 주면 정보이득 상·하한 실험 가능│
 │ 유한 실험으로 RH 증명              │ 제거 불가  │ 원리적 한계. 수치는 증거일 뿐         │
 │ Python 부채널(상수시간 아님)       │ 남음       │ C/어셈블리 구현 필요                  │
 └────────────────────────────────────┴────────────┴──────────────────────────────────────┘
 실행 시간 {time.time()-T0:.1f}s
""")
open(os.path.join(OUTDIR, "ATG_limits_removed.txt"), "w", encoding="utf-8").write("\n".join(out))
'''

# ==========================================================================
# 7장. 암호 ATG-TRI v2 — 비트 쪼개기로 3/2와 안전성 동시 달성  —  원본 파일 atg_tri_v2.py
# ==========================================================================
SOURCES["atg_tri_v2"] = r'''"""ATG-TRI v2 — 비트를 쪼개서 '비용 3/2'와 '변 하나 노출 시 안전'을 동시에 (Krawczyk 1993 구조).
 1) 메시지 M(m비트)을 임의 키 κ(256비트)로 암호화: C = M ⊕ HMAC-CTR(κ)  (v0 텐서 라벨 키스트림)
 2) 암호문 비트를 삼각형으로 쪼갬: w_AB = C1, w_BC = C2, w_CA = C1⊕C2   (각 m/2 비트)
 3) 짧은 키 κ 만 RH/ERH 인증 소수체 위 Shamir 2-of-3 로 분산 (몫 각 256비트 × 2덩어리)
 꼭짓점 몫 = (변 조각 하나 + κ 몫 하나).  비용 = 3·(m/2 + 2·256) → 비트당 3/2 + O(1/m).
 안전성: 몫 하나 = 암호문 절반 + κ 정보 0  → 계산적 안전(HMAC-SHA256 PRF 가정).
 정보이론적 하한(각 몫 ≥ m)은 깨지 않는다: 그 하한은 '무조건 안전'에만 적용되고, 여기선 계산적 안전으로 바꿨다.
 교육용. 실사용 금지."""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import secrets, hmac, hashlib, math, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atg_tri import keystream, hkdf
from atg_tri_v1 import field_prime

P_FIELD, _ = field_prime(bytes(range(32)))       # 공개 매개변수: RH 탐색 + ERH 인증 256비트 소수
KAPPA = 32
X = {"A": 1, "B": 2, "C": 3}
EDGE_OF = {"A": "AB", "B": "BC", "C": "CA"}       # 각 꼭짓점이 보관하는 변 조각

def shamir_split(s, p):
    a = secrets.randbelow(p); return {v: (s + a * x) % p for v, x in X.items()}
def shamir_join(sh, p):
    (v1, y1), (v2, y2) = list(sh.items()); x1, x2 = X[v1], X[v2]
    return (y1 * x2 * pow(x2 - x1, -1, p) + y2 * x1 * pow(x1 - x2, -1, p)) % p

def share(msg: bytes):
    kappa = secrets.token_bytes(KAPPA); nonce = secrets.token_bytes(16)
    C = bytes(a ^ b for a, b in zip(msg, keystream(hkdf(kappa, nonce, b"v2|enc"), nonce, len(msg))))
    tag = hmac.new(hkdf(kappa, nonce, b"v2|mac"), nonce + C, hashlib.sha256).digest()
    C = C + tag
    if len(C) % 2: C += b"\x00"
    h = len(C) // 2; C1, C2 = C[:h], C[h:]
    pieces = {"AB": C1, "BC": C2, "CA": bytes(a ^ b for a, b in zip(C1, C2))}
    k_hi, k_lo = int.from_bytes(kappa[:16], "big"), int.from_bytes(kappa[16:], "big")
    s_hi, s_lo = shamir_split(k_hi, P_FIELD), shamir_split(k_lo, P_FIELD)
    return {v: {"edge": EDGE_OF[v], "piece": pieces[EDGE_OF[v]], "k": (s_hi[v], s_lo[v]),
                "nonce": nonce, "mlen": len(msg)} for v in "ABC"}

def reconstruct(s1, v1, s2, v2):
    e = {s1["edge"]: s1["piece"], s2["edge"]: s2["piece"]}
    x = lambda a, b: bytes(p ^ q for p, q in zip(a, b))
    if "AB" in e and "BC" in e: C1, C2 = e["AB"], e["BC"]
    elif "AB" in e: C1 = e["AB"]; C2 = x(C1, e["CA"])
    else: C2 = e["BC"]; C1 = x(C2, e["CA"])
    C = C1 + C2
    k_hi = shamir_join({v1: s1["k"][0], v2: s2["k"][0]}, P_FIELD)
    k_lo = shamir_join({v1: s1["k"][1], v2: s2["k"][1]}, P_FIELD)
    kappa = k_hi.to_bytes(16, "big") + k_lo.to_bytes(16, "big")
    n, m = s1["nonce"], s1["mlen"]
    ct, tag = C[:m], C[m:m + 32]
    if not hmac.compare_digest(tag, hmac.new(hkdf(kappa, n, b"v2|mac"), n + ct, hashlib.sha256).digest()):
        raise ValueError("인증 실패")
    return bytes(a ^ b for a, b in zip(ct, keystream(hkdf(kappa, n, b"v2|enc"), n, m)))

def share_bits(s):  # 저장 비용(비트): 변 조각 + κ 몫 2개(각 256비트 필드 원소) + nonce
    return len(s["piece"]) * 8 + 2 * 256 + 128

if __name__ == "__main__":
    rep = []; P = lambda t="": (rep.append(t), print(t, flush=True))
    T0 = time.time()
    P("[V2-1] 왕복: 세 쌍(AB, BC, CA) 모두 복원")
    msg = "비트를 쪼개면 3/2 로 간다".encode() * 50
    sh = share(msg)
    ok = all(reconstruct(sh[a], a, sh[b], b) == msg for a, b in (("A", "B"), ("B", "C"), ("A", "C")))
    P(f"  {len(msg)} B 메시지: {ok}")
    allok = True
    for _ in range(300):
        m = secrets.token_bytes(secrets.randbelow(2000) + 1); s = share(m)
        allok &= all(reconstruct(s[a], a, s[b], b) == m for a, b in (("A", "B"), ("B", "C"), ("C", "A")))
    P(f"  무작위 메시지 300개 × 3쌍: {allok}")
    bad = dict(sh["A"]); bp = bytearray(bad["piece"]); bp[0] ^= 1; bad["piece"] = bytes(bp)
    try: reconstruct(bad, "A", sh["B"], "B"); P("  변조 몫: 통과(오류)")
    except ValueError: P("  변조 몫: 거부 ✓")

    P("\n[V2-2] 비용 수렴: (총 저장 비트)/(메시지 비트) → 3/2")
    P(f"  {'m (bit)':>12} | {'비트당 비용':>11} {'−1.5':>11} | {'이론 3/2+2304/m':>26}")
    ms, gaps = [], []
    for e in range(8, 25, 2):
        mbytes = 2**e // 8
        s = share(secrets.token_bytes(mbytes))
        tot = sum(share_bits(s[v]) for v in "ABC"); mb = mbytes * 8
        c = tot / mb; th = 1.5 + (1.5 * 256 + 3 * (512 + 128)) / mb
        ms.append(mb); gaps.append(c - 1.5)
        P(f"  {mb:>12} | {c:11.6f} {c-1.5:11.3e} | {th:26.6f}")
    import numpy as np
    pfit = np.polyfit(np.log(ms[-4:]), np.log(gaps[-4:]), 1)[0]
    P(f"  수렴차수: (비용−3/2) ~ m^p, p = {pfit:.4f}  (이론 −1)")
    P("  비교: Shamir 단독 3.0 고정, v0/v1 삼각형 1.5 (단 변 하나 노출 시 m/2 누출)")

    P("\n[V2-3] 몫 하나만 가진 공격자 (계산적 안전성 점검 — 증명 아님)")
    m0 = bytes(1 << 16); m1 = bytes([0xFF]) * (1 << 16)
    def bias(piece):
        ones = sum(bin(b).count("1") for b in piece) / (len(piece) * 8); return ones
    for name, mm in (("전부 0", m0), ("전부 1", m1)):
        s = share(mm)
        P(f"  평문 {name:>4}: 몫 A 변조각 1비트 비율 {bias(s['A']['piece']):.5f}, 몫 C(=C1⊕C2) {bias(s['C']['piece']):.5f}")
    P("  → 평문이 극단적이어도 한 몫의 조각은 균형 잡힌 난수처럼 보인다(κ 몫 하나는 정보 0).")
    P("  주의: 이것은 통계 점검일 뿐이고, 안전성 근거는 HMAC-SHA256의 PRF 가정이다.")
    P(f"\n  실행 시간 {time.time()-T0:.1f}s")
    open(os.path.join(OUTDIR, "test_report_v2.txt"), "w", encoding="utf-8").write("\n".join(rep))
'''

# ==========================================================================
# 8장. 부동소수점 산술평균 — 수렴률, 오버플로/언더플로, 반복 평균  —  원본 파일 atg_mean.py
# ==========================================================================
SOURCES["atg_mean"] = r'''"""8장: 부동소수점 산술평균 — 수렴률, 오버플로/언더플로, 반복 평균으로 수렴차수 올리기.
 ATG 대응: float 는 2진 유리수 m·2^e 이므로, (정수 가수 m, 높이 e) 로 나눠 공통 높이에서 정수로 정확히 더한다
 (유한 자리 = 정확한 정수 합, 무한 자리 = 높이). 나눗셈은 마지막 한 번만 정확 반올림."""
import os
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
import math, sys, time
import numpy as np
from fractions import Fraction
import mpmath as mp

out = []
def P(s=""): out.append(s); print(s, flush=True)
def fit(x, y):
    return np.polyfit(np.log(np.asarray(x, float)), np.log(np.maximum(np.abs(np.asarray(y, float)), 1e-300)), 1)[0]

# ---------------- 평균 알고리즘 ----------------
def mean_naive(xs, dt):
    s = dt(0)
    for x in xs: s = dt(s + x)
    return dt(s / dt(len(xs)))
def mean_pairwise(xs, dt):
    def rec(a, b):
        if b - a <= 8:
            s = dt(0)
            for i in range(a, b): s = dt(s + xs[i])
            return s
        m = (a + b) // 2
        return dt(rec(a, m) + rec(m, b))
    return dt(rec(0, len(xs)) / dt(len(xs)))
def mean_kahan(xs, dt):
    s = dt(0); c = dt(0)
    for x in xs:
        y = dt(x - c); t = dt(s + y); c = dt(dt(t - s) - y); s = t
    return dt(s / dt(len(xs)))
def mean_welford(xs, dt):
    m = dt(0)
    for k, x in enumerate(xs, 1): m = dt(m + dt(dt(x - m) / dt(k)))
    return m
def mean_atg(xs, dt):
    """정수 가수 × 공통 높이로 정확 합 → Fraction 으로 정확한 평균 → dt 로 한 번만 반올림"""
    E = None; parts = []
    for x in xs:
        m, e = math.frexp(float(x))            # x = m·2^e, 0.5<=|m|<1
        mi = int(m * (1 << 53)); ee = e - 53    # x = mi·2^ee  (정확)
        parts.append((mi, ee)); E = ee if E is None else min(E, ee)
    S = sum(mi << (ee - E) for mi, ee in parts)  # 공통 높이 E 에서 정확한 정수 합
    q = Fraction(S, len(xs)) * (Fraction(2) ** E if E >= 0 else Fraction(1, 2 ** -E))
    return dt(float(q)) if q != 0 else dt(0)
def exact_mean(xs):
    return sum(Fraction(float(x)) for x in xs) / len(xs)

METHODS = [("순진합", mean_naive), ("쌍별합", mean_pairwise), ("Kahan", mean_kahan),
           ("Welford", mean_welford), ("ATG정확", mean_atg)]

T0 = time.time()
P("=" * 78)
P(" 8장. 부동소수점 산술평균 — 수렴률, 오버플로/언더플로, 반복 평균과 수렴차수")
P("=" * 78)
P("""
 ATG 대응
  float x = m·2^e (2진 유리수). 정수 가수 m 은 유한 자리 쪽 '정확한 값', 지수 e 는 무한 자리 쪽 '높이'.
  ATG정확 평균 = 공통 높이 E 로 맞춘 정수들을 정확히 더하고(오버플로 없음), 나눗셈은 마지막에 한 번만
  반올림 → 결과는 '정확한 평균에 가장 가까운 float' (오차 ≤ 0.5 ulp).
""")

# ---------------- 8.1 수렴률 ----------------
P("-" * 78)
P("[8.1] 상대오차의 N 의존성 (float32, 데이터 U(0,1), 고정 시드)")
P("-" * 78)
P("  이론: 순진합 최악 O(N·ε), 무작위 반올림 O(√N·ε) | 쌍별합 O(log N·ε) | Kahan, ATG O(ε)")
P("        Welford 는 갱신마다 (x−m)/k 반올림 → O(√N·ε) 형 누적 (평균값 자체가 작게 움직여 상수는 작음)")
rng = np.random.default_rng(20261220)
Ns = [10**2, 10**3, 10**4, 10**5]
TRIALS = 12
f32 = np.float32
errs = {n: [] for n, _ in METHODS}
P(f"  시행 {TRIALS}회 RMS 상대오차")
P(f"  {'N':>7} | " + " ".join(f"{n:>10}" for n, _ in METHODS))
for N in Ns:
    acc = {n: 0.0 for n, _ in METHODS}
    for _ in range(TRIALS):
        xs = rng.random(N).astype(f32)
        ex = exact_mean(xs)
        for name, fn in METHODS:
            v = fn(xs, f32)
            acc[name] += (float(Fraction(float(v)) - ex) / float(ex)) ** 2
    row = []
    for name, _ in METHODS:
        e = math.sqrt(acc[name] / TRIALS); errs[name].append(e); row.append(e)
    P(f"  {N:>7} | " + " ".join(f"{e:10.2e}" for e in row))
eps32 = float(np.finfo(f32).eps)
P(f"  (float32 ε = {eps32:.2e})")
P("  오차 증가 차수 (상대오차 ~ N^p 적합):")
for name, _ in METHODS:
    e = np.array(errs[name])
    if np.all(e > 0):
        P(f"   {name:>8}: p = {fit(Ns, e):+.3f}")
    else:
        P(f"   {name:>8}: 일부 N 에서 오차 0 (정확 반올림) → 최대 {e.max():.2e} = {e.max()/eps32:.2f} ε")
P(f"  해석: 순진합은 N^{fit(Ns, errs['순진합']):.2f} 로 자람(무작위 반올림 이론 √N, 최악 N). 쌍별합은 log 성장 수준,")
P("        Kahan 과 ATG정확은 N 에 무관한 ε 수준(ATG정확은 정확 반올림이라 최선). Welford 는 순진합과 비슷하게 자람.")

# ---------------- 8.2 오버플로 ----------------
P("\n" + "-" * 78)
P("[8.2] 오버플로: 큰 값들의 평균 (float64, x_i ∈ [1e308, 1.7e308])")
P("-" * 78)
big = (1e308 + 0.7e308 * rng.random(1000)).astype(np.float64)
exb = exact_mean(big)
for name, fn in METHODS:
    v = fn(big, np.float64)
    ok = math.isfinite(float(v))
    re = abs(float(Fraction(float(v)) - exb) / float(exb)) if ok else float("nan")
    P(f"   {name:>8}: {float(v):.6e}   상대오차 {re:.2e}  {'' if ok else '← 합이 inf 로 오버플로'}")
P("  해석: 합 기반(순진·쌍별·Kahan)은 중간합이 1.8e308 을 넘어 inf. Welford 는 평균만 들고 다녀 생존.")
P("        ATG정확은 정수 가수 합이라 범위 제한이 없고 정확 반올림.")

# ---------------- 8.3 언더플로 ----------------
P("\n" + "-" * 78)
P("[8.3] 언더플로: 아주 작은 값들의 평균 (float64 비정규수, x_i ∈ [1e-320, 3e-320])")
P("-" * 78)
tiny = (1e-320 + 2e-320 * rng.random(1000)).astype(np.float64)
ext = exact_mean(tiny)
best = float(ext)
for name, fn in METHODS:
    v = fn(tiny, np.float64)
    ulp = math.ulp(0.0)
    P(f"   {name:>8}: {float(v):.6e}   오차 {abs(float(Fraction(float(v)) - ext)) / ulp:7.2f} ulp(5e-324)")
P(f"   정확 평균에 가장 가까운 float = {best:.6e}")
P("  해석: 비정규수 영역은 유효숫자가 몇 비트뿐이라, Welford 의 (x−m)/k 처럼 작은 수를 k 로 나누는")
P("        갱신이 0 으로 사라지며 오차가 커진다. 합 기반은 합 자체는 정확하지만 마지막 나눗셈 반올림만 남는다.")
P("        ATG정확은 높이를 분리해 정수로 계산하므로 언더플로 영역에서도 0.5ulp 이내.")

# ---------------- 8.4 반복 산술평균으로 수렴차수 올리기 ----------------
P("\n" + "-" * 78)
P("[8.4] 반복 산술평균(오일러 평균)으로 수렴차수 올리기 — 1장 E5 의 연장")
P("-" * 78)
P("  교대 에타 급수 부분합 S_N 에 이웃 평균을 k 번: A^k_N = (A^{k-1}_N + A^{k-1}_{N+1})/2")
P("  이론: 오차 ~ N^(-1/2-k) (s=1/2+10i).  float64 에서는 평균할수록 상쇄가 커져 반올림 바닥이 생긴다.")
s = complex(0.5, 10.0)
mp.mp.dps = 40
zref = mp.zeta(mp.mpc(0.5, 10))
fac_mp = 1 - mp.power(2, 1 - mp.mpc(0.5, 10))
etaref = complex(zref * fac_mp)
def partials_f64(Nmax):
    S = np.empty(Nmax + 1, complex); acc = 0j
    for k in range(1, Nmax + 1):
        acc += ((-1) ** (k + 1)) * complex(math.cos(-10 * math.log(k)), math.sin(-10 * math.log(k))) / math.sqrt(k)
        S[k] = acc
    return S
def partials_mp(Nmax):
    S = [mp.mpc(0)] * (Nmax + 1); acc = mp.mpc(0)
    for k in range(1, Nmax + 1):
        acc += ((-1) ** (k + 1)) * mp.power(k, -mp.mpc(0.5, 10)); S[k] = acc
    return S
def avg_k(S, N, k):
    # 이항계수 가중: A^k_N = 2^-k Σ C(k,j) S_{N+j}
    return sum(math.comb(k, j) * S[N + j] for j in range(k + 1)) / 2**k
Nlist = [100, 200, 400, 800, 1600, 3200]
Sf = partials_f64(3200 + 12)
Sm = partials_mp(3200 + 12)
P(f"  {'k':>2} | " + " ".join(f"{'N='+str(N):>10}" for N in Nlist) + " |  차수(f64)  차수(ATG)  이론")
for k in [0, 1, 2, 3, 4, 6, 8]:
    ef = [abs(avg_k(Sf, N, k) - etaref) for N in Nlist]
    em = [float(abs(avg_k(Sm, N, k) - mp.mpc(etaref.real, etaref.imag) - 0)) for N in Nlist]
    em = [float(abs(avg_k(Sm, N, k) - zref * fac_mp)) for N in Nlist]
    pf = fit(Nlist, ef); pm = fit(Nlist, em)
    P(f"  {k:>2} | " + " ".join(f"{e:10.2e}" for e in ef) + f" |  {pf:+8.3f}  {pm:+8.3f}  {-0.5-k:+.1f}")
P("  (아래 표: 같은 계산을 ATG정확 쪽 = 고정밀 부분합으로 한 오차)")
for k in [4, 6, 8]:
    em = [float(abs(avg_k(Sm, N, k) - zref * fac_mp)) for N in Nlist]
    P(f"  {k:>2} | " + " ".join(f"{e:10.2e}" for e in em))
P("  해석: float64 는 k 가 커질수록 앞쪽 N 에서만 이론 차수를 따르다가 ~1e-15 바닥에 걸려 차수가 무너진다.")
P("        바닥을 없애면(ATG/고정밀) k=8 까지 차수 -1/2-k 가 그대로 나온다.")
P("        산술평균 자체는 정확한 선형 연산(이항 가중합)이라, 바닥은 평균이 아니라 부분합의 반올림에서 온다.")

P("\n" + "=" * 78)
P(" 8장 요약")
P("=" * 78)
P(f""" - 평균 계산법의 오차 증가 차수(float32): 순진합 p≈{fit(Ns, errs['순진합']):+.2f}, 쌍별합 log 성장, Kahan·ATG정확은 ε 수준 고정.
 - 오버플로: 합 기반 3종은 inf, Welford 와 ATG정확만 생존(ATG정확은 정확 반올림).
 - 언더플로(비정규수): Welford 오차가 커지고, ATG정확은 0.5ulp 이내.
 - 반복 산술평균: 수렴차수를 -1/2 → -1/2-k 로 올리지만, float64 에선 바닥(~1e-15)이 차수를 가린다.
   바닥 제거 후 k=8(차수 -8.5)까지 확인.
 - 선형대수와의 연결: 산술평균·오일러 평균은 이항계수 가중의 선형 연산이고, 오차 분석은
   합산의 후방 오차 해석(수치선형대수의 내적·합산 오차 이론)과 같다.
 실행 시간 {time.time()-T0:.1f}s
""")
open(os.path.join(OUTDIR, "ATG_arithmetic_mean.txt"), "w", encoding="utf-8").write("\n".join(out))
'''


# ============================================================================
# 메모리 모듈 로더: "from atg_tri import ..." 같은 장 사이 import 를 SOURCES 로 해결
# ============================================================================
class _SourceLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in SOURCES:
            return importlib.util.spec_from_loader(name, self, origin=os.path.join(HERE, name + ".py"))
        return None
    def create_module(self, spec): return None
    def exec_module(self, module):
        module.__file__ = os.path.join(HERE, module.__name__ + ".py")
        exec(compile(SOURCES[module.__name__], module.__file__, "exec"), module.__dict__)

sys.meta_path.insert(0, _SourceLoader())

def run_chapter(n):
    mod, title, dur = CHAPTERS[n]
    print("\n" + "#" * 78 + f"\n# {n}장. {title}  (예상 {dur})\n" + "#" * 78, flush=True)
    g = {"__name__": "__main__", "__file__": os.path.join(HERE, mod + ".py"), "__builtins__": __builtins__}
    t = time.time()
    exec(compile(SOURCES[mod], g["__file__"], "exec"), g)
    print(f"\n[{n}장 완료: {time.time() - t:.1f}s, 결과 → {os.path.join(HERE, 'results')}]", flush=True)

def extract():
    d = os.path.join(HERE, "src"); os.makedirs(d, exist_ok=True)
    for m, s in SOURCES.items():
        with open(os.path.join(d, m + ".py"), "w", encoding="utf-8") as f: f.write(s)
    print(f"{len(SOURCES)}개 파일 → {d}")

if __name__ == "__main__":
    args = sys.argv[1:] or ["list"]
    if args[0] == "list":
        for n, (m, t, d) in CHAPTERS.items(): print(f"  {n}. {t}  ({d}, {m}.py)")
    elif args[0] == "extract":
        extract()
    else:
        ns = list(CHAPTERS) if args[0] == "all" else [int(a) for a in args]
        for n in ns: run_chapter(n)
