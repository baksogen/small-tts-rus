# small-tts, adapted from Vox Lilt. One character per phone, space for silence.
P = ' iIeaAOoUuV@REywrlmnNszSZfvTDhpbtdkgYWQBC'
V = 'iIeaAOoUuV@REYWQ'

def table(s):
  return dict(pair.split(':') for pair in s.split())

words = table("""
a:@ about:@bWt above:@bVv across:@krOs again:@gen ago:@go ai:EY allows:@lWz
almost:Olmost also:Olso always:OlwEz amazing:@mEzIN america:@merIk@ another:@nVDR
answer:ansR any:eni anyone:eniwVn anything:eniTIN april:Epr@l are:Ar around:@rWnd
artificial:Art@fIS@l as:az away:@wE banana:b@nan@ be:bi beautiful:byut@f@l because:bIkOz
been:bIn before:bIfOr begin:bIgIn behind:bIhYnd believe:bIliv beyond:biAnd bite:bYt
both:boT bread:bred break:brEk breath:breT brother:brVDR build:bIld built:bIlt bus:bVs
busy:bIzi button:bVt@n buy:bY by:bY byte:bYt california:kal@fOrny@ car:kAr care:ker
carry:keri center:sentR challenge:Bal@nC cheese:Biz children:BIldr@n china:BYn@
chinese:BYniz chocolate:BOkl@t city:sIti climb:klYm close:kloz coffee:kOfi come:kVm
common:kAm@n computer:k@mpyutR connection:k@nekS@n cook:kUk cough:kOf couple:kVp@l
course:kOrs dependencies:dIpend@nsiz didnt:dId@nt difference:dIfr@ns different:dIfr@nt
digital:dICIt@l do:du does:dVz dog:dOg doing:duIN dollar:dAlR done:dVn dont:dont
door:dOr e:i early:Rli easy:izi eleven:Ilev@n engineer:enC@nir english:INglIS
enough:InVf even:iv@n evening:ivnIN every:evri everyday:evridE everyone:evriwVn
everything:evriTIN exactly:Igzaktli example:Igzamp@l excited:IksYtId eye:Y family:fam@li
father:fADR favorite:fEvr@t feather:feDR finally:fYn@li floor:flOr fly:flY foot:fUt
for:fOr forgot:fRgAt four:fOr fourteen:fOrtin friday:frYdE friend:frend from:frVm
front:frVnt full:fUl future:fyuBR garden:gArd@n get:get girl:gRl give:gIv goes:goz
going:goIN gone:gOn great:grEt guide:gYd has:haz have:hav he:hi head:hed heart:hArt
hello:h@lo here:hir hey:hE hour:Wr how:hW human:hyum@n hundred:hVndr@d i:Y im:Ym
important:ImpOrt@nt intelligence:Intel@C@ns interesting:Intr@stIN into:Intu is:Iz
isnt:Iz@nt ive:Yv january:CanyuEri judge:CVC juice:Cus july:CulY june:Cun key:ki
kind:kYnd kitchen:kIB@n know:no language:laNgwIC later:lEtR laugh:laf learn:lRn
leave:liv light:lYt listen:lIs@n live:lIv lived:lIvd local:lok@l london:lVnd@n long:lON
loose:lus love:lVv lovely:lVvli machine:m@Sin many:meni matrix:mEtrIks me:mi
measure:meZR merry:meri million:mIly@n minute:mIn@t model:mAd@l moment:mom@nt
monday:mVndE monkey:mVNki month:mVnT most:most mother:mVDR move:muv movie:muvi
music:myuzIk my:mY natural:naBr@l neural:nUr@l new:nu nineteen:nYntin ninety:nYnti
noise:nQz noisy:nQzi nothing:nVTIN november:novembR now:nW ocean:oS@n october:AktobR
of:@v often:Of@n once:wVns one:wVn only:onli open:op@n openai:op@nEY orange:Or@nC
other:VDR our:Wr over:ovR own:on paper:pEpR paris:perIs people:pip@l person:pRs@n
piano:piano please:pliz pretty:prIti previous:privi@s program:program
pronunciation:pr@nVnsiES@n pure:pyUr put:pUt python:pYTAn quality:kwAl@ti
question:kwesB@n quiet:kwY@t rained:rEnd read:rid ready:redi real:ri@l really:ri@li
remember:rImembR repeat:rIpit robot:robAt rule:rul said:sed save:sEv say:sE says:sez
science:sY@ns second:sek@nd sentence:sent@ns seven:sev@n she:Si shoe:Su sign:sYn
singing:sININ single:sINg@l slowly:sloli sofa:sof@ soft:sOft some:sVm someone:sVmwVn
something:sVmTIN sometimes:sVmtYmz song:sON source:sOrs sugar:SUgR sure:SUr
synthesis:sInT@sIs synthesizer:sInT@sYzR system:sIst@m table:tEb@l talk:tOk
technology:teknAl@Ci than:Dan that:Dat the:D@ their:Der them:Dem then:Den there:Der
these:Diz they:DE thing:TIN this:DIs those:Doz though:Do thought:TOt through:Tru
thumb:TVm to:tu today:t@dE together:t@geDR tomorrow:t@mAro tonight:t@nYt too:tu
touch:tVB tts:tities tuesday:tuzdE two:tu united:yunYtId upon:@pAn us:Vs use:yuz
uses:yuzIz using:yuzIN usual:yuZu@l usually:yuZu@li very:veri view:vyu village:vIl@C
vine:vYn visitor:vIzItR walk:wOk want:wAnt war:wOr warm:wOrm was:wVz watch:wAB
water:wOtR we:wi weather:weDR wednesday:wenzdE welcome:welk@m were:wR what:wVt where:wer
who:hu whole:hol why:wY win:wIn wind:wInd window:wIndo without:wIDWt woman:wUm@n
women:wImIn wonderful:wVndRf@l wont:wont writing:rYtIN written:rIt@n wrong:rON yes:yes
you:yu young:yVN your:yOr youre:yOr yourself:yRself youve:yuv zero:ziro
""")
rules = table("""
ai:E air:er alk:Ok all:Ol ar:Ar au:O augh:O aw:O ay:E c:k ch:B cial:S@l ck:k dge:C e_:
ea:i ear:ir ee:i ei:E eigh:E er:R ew:yu ful:f@l i:I ie:i ie_:Y igh:Y ild:Yld ind:Ynd
ing:IN ir:R ize:Yz j:C kn:n ment:m@nt ness:n@s ng:N nge:nC nk:Nk o:A o_:o oa:o oi:Q
old:old oo:u ood:Ud ook:Uk or:Or ou:W ough:Vf ould:Ud ous:@s ousa:Wz@ ouse:Ws ow:W ow_:o
oy:Q ph:f q:k qu:kw sch:sk sh:S sion:Z@n syll:sIl tch:B th:T tial:S@l tion:S@n ture:BR
u:V ue:u ur:R wh:w wor:wR wr:r x:ks ye_:Y ype:Yp
""")

def read(w):
  if w in words: return words[w]
  if w.endswith('s') and (w[:-1] in words or len(w)>4 and w.endswith(('es','ings'))
      and not w.endswith(('ches','shes','xes','sses','zes'))):
    p = read(w[:-1])
    return p + ('s' if p[-1] in 'ptkfT' else 'Iz' if p[-1] in 'szSZBC' else 'z')
  if len(w)>4 and w.endswith('ing'):
    r = w[:-3]
    if r in words or r.endswith('y'): return read(r)+'IN'
    if r+'e' in words or r[-1] in 'vnz' and r[-2] in 'io': return read(r+'e')+'IN'
  if len(w)>4 and w.endswith('ed') and w[-3] not in 'aeiouy':
    r = w[:-2]
    p = read(r+'e' if r+'e' in words else r)
    return p + ('Id' if p[-1] in 'td' else 't' if p[-1] in 'pkfsSTB' else 'd')

  # Longest match first. The underscore marks a word ending.
  out = ''
  w += '_'
  while len(w)>1:
    a,b,c,d = (w+'   ')[:4]
    n = next((k for k in (4,3,2) if w[:k] in rules),1)
    prev = out[-1:]
    seen = any(v in V for v in out)
    if n>1: p = rules[w[:n]]
    elif a in 'aeiou' and b not in 'aeiouywx' and (
        c=='e' and d in '_ds' or c=='y' and d=='_' or w[1:5]=='tion'):
      p = ('E','i','Y','o','yu')['aeiou'.index(a)]
    elif a in 'cg' and b in 'eiy': p = 's' if a=='c' else 'C'
    elif a=='e' and b in 'sd' and c=='_' and seen:
      p = 'I' if prev in ('szSBCZ' if b=='s' else 'td') else ''
    elif w=='s_' and prev in V+'ndgbvylmrN': p = 'z'
    elif a=='y' and b not in 'aeiou_': p = 'I'
    elif w=='y_': p = 'i' if seen else 'Y'
    elif w=='le_' and prev not in V+'y': p = '@l'
    else:
      p = rules.get(a,a)
      n += a==b
    out += p
    w = w[n:]
  return out

def phones(ws):
  result = []
  for j,w in enumerate(ws):
    p = read(w)
    vs = [i for i,c in enumerate(p) if c in V]
    k = next((i for i in vs if p[i]!='@'),vs[0] if vs else 0)
    if len(vs)>1 and w in 'computer about before hello believe remember behind connection without today together tomorrow tonight example around because begin repeat above'.split():
      k = vs[1]
    weak = w in 'a an the of and or to as is it on at in with for by are has that can will was from be do could would should were'.split()
    for i,c in enumerate(p):
      def dist(x): return abs(x-i)+.3*(x<i)
      stress = abs(k-i)<=2 and p[k]!='@' and all(dist(x)>=dist(k) for x in vs[:4])
      result.append((P.index(c),(i==0)-.5,(i+1==len(p))-.5,stress-.5,j==len(ws)-1,weak,i==k,j))
  return result

def phrases(text):
  ws = []
  w = ''
  for c in text.lower().strip()+'.':
    if 'a'<=c<='z':
      w += c
    elif c not in "'’":
      ws.extend(w[i:i+80] for i in range(0,len(w),80))
      w = ''
      if c in '0123456789':
        ws.append('zero one two three four five six seven eight nine'.split()[int(c)])
      if ws and (c in '.,!?;:\n' or len(ws)>28):
        yield ws,c
        ws = []
