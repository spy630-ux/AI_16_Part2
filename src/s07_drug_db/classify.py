import re
INJ_NAME=re.compile(r'(주사|주\d|주\(|주$|주_|주\[|주\s|펜주|프리필드|시린지|바이알|앰플|오토인젝터|인젝터|카트리지주|주키트|주\-)')
INJ_CHART=re.compile(r'(주사|바이알|앰플|프리필드|시린지|카트리지|수액|백에 충|백에 들)')
INJ_FORM=re.compile(r'(주사|주입|이식)')
HOSP_ONLY=re.compile(r'(혈액원|혈장|적혈구|혈소판|투석|관류액|조영|혈액대용|수액|링거액|진단용|체외진단|방사성|테크네튬|의료용\s*(산소|가스)|아산화질소|액화산소|헬륨|이산화탄소|에어로졸흡입마취|흡입마취|세보플루란|데스플루란|이소플루란)')
# self-injectable ingredients (Korean or English fragments)
SELF=[r'인슐린',r'insulin',r'세마글루티드',r'semaglutide',r'리라글루티드',r'liraglutide',r'둘라글루티드',r'dulaglutide',r'티르제파티드',r'tirzepatide',r'엑세나타이드',r'exenatide',r'릭시세나티드',r'lixisenatide',
 r'에녹사파린',r'enoxaparin',r'달테파린',r'dalteparin',r'나드로파린',r'nadroparin',r'폰다파리눅스',r'fondaparinux',
 r'아달리무맙',r'adalimumab',r'에타너셉트',r'etanercept',r'골리무맙',r'golimumab',r'세르톨리주맙',r'certolizumab',r'세쿠키누맙',r'secukinumab',r'익세키주맙',r'ixekizumab',r'우스테키누맙',r'ustekinumab',r'구셀쿠맙',r'guselkumab',r'리산키주맙',r'risankizumab',r'두필루맙',r'dupilumab',r'트랄로키누맙',r'tralokinumab',r'오말리주맙',r'omalizumab',r'메폴리주맙',r'mepolizumab',r'에볼로쿠맙',r'evolocumab',r'알리로쿠맙',r'alirocumab',
 r'테리파라타이드',r'teriparatide',r'아발로파라타이드',r'abaloparatide',r'소마트로핀',r'somatropin',r'소마트로곤',r'somatrogon',r'폴리트로핀',r'follitropin',r'코리오고나도트로핀',r'choriogonadotropin',r'가니렐릭스',r'ganirelix',r'세트로렐릭스',r'cetrorelix',r'메노트로핀',r'menotropin',
 r'수마트립탄',r'sumatriptan',r'에레누맙',r'erenumab',r'갈카네주맙',r'galcanezumab',r'프레마네주맙',r'fremanezumab',r'글루카곤',r'glucagon',
 r'인터페론\s*베타',r'interferon beta',r'글라티라머',r'glatiramer',r'오파투무맙',r'ofatumumab',r'메토트렉세이트.*(펜|프리필드)',r'아바타셉트',r'abatacept',r'토실리주맙',r'tocilizumab',r'에페글레나타이드',r'efpeglenatide',r'컨시주맙',r'concizumab',r'이카티반트',r'icatibant',r'에미시주맙',r'emicizumab']
SELF_RE=re.compile('|'.join(SELF),re.I)
EPI=re.compile(r'(에피네프린|epinephrine)',re.I)
NONINJ_NAME=re.compile(r'(정|캡슐|캅셀|패취|패치|플라스타|시럽|건조시럽|산|과립|연고|크림|겔|젤|로션|점안|점이|점비|좌제|좌약|좌제|트로키|껌|필름|스프레이|흡입|에어로솔|외용|내복|현탁|액)')
UD_INJ=re.compile(r'(정맥|근육|피하|척수강|복강|관절강)\s*(내)?\s*(으로)?\s*(주사|주입|점적)')
def form_group(name,chart,dur_form,ud=''):
    s=dur_form or ''
    if s: inj=bool(INJ_FORM.search(s)) or bool(INJ_NAME.search(name))
    else:
        inj=bool(INJ_NAME.search(name))
        if not inj and not NONINJ_NAME.search(name):
            inj=('주사' in (chart or '')) or bool(UD_INJ.search(ud[:300]))
    return 'inj' if inj else 'non'
def is_self_inj(name,ingr):
    t=(name or '')+' '+(ingr or '')
    if SELF_RE.search(t): return True
    if EPI.search(t) and re.search(r'(펜|오토|인젝터|자가)',name): return True
    return False
def hospital_only(name,chart):
    return bool(HOSP_ONLY.search(name)) 
