// 공통 왼쪽 메뉴 (C4). 세 화면이 같은 사이드바를 쓴다. 코드 출처: 직접 작성.
(function () {
  const items = [
    { href: '/static/dashboard.html', label: '대시보드', desc: '담당자: 접수함, 배정, 지연 위험', key: 'dashboard' },
    { href: '/static/citizen.html', label: '질문 창구', desc: '민원인: 규정 질문, 접수번호 조회', key: 'citizen' },
    { href: '/static/submit.html', label: '민원 접수', desc: '민원인: 자연어로 신고', key: 'submit' },
  ];
  const here = location.pathname.split('/').pop().replace('.html', '');
  const nav = document.createElement('nav');
  nav.className = 'sidenav';
  nav.innerHTML = `
    <a class="brand" href="/static/dashboard.html"><span class="mark"></span><span><b>311 Delay Advisor</b><small>뉴욕시 도로 민원 지연 예측 지원</small></span></a>
    <div class="menu">${items.map(i => `<a href="${i.href}" class="${i.key === here ? 'on' : ''}"><span class="lbl">${i.label}</span><span class="dsc">${i.desc}</span></a>`).join('')}</div>
    <div class="foot" id="sidenavStatus">서버 확인 중</div>`;
  document.body.prepend(nav);
  document.body.classList.add('has-sidenav');
  fetch(location.origin + '/health').then(r => r.json()).then(h => {
    document.getElementById('sidenavStatus').innerHTML =
      `<span class="dot on"></span>모델 ${h.model ? '로드' : '없음'}<br>규정 문단 ${h.regulation_passages}개<br>LLM ${h.llm && h.llm.provider ? h.llm.provider + ' / ' + h.llm.model : '미연결 (근거 문단만)'}<br>검색 ${h.llm ? h.llm.retriever : '-'}`;
  }).catch(() => { document.getElementById('sidenavStatus').innerHTML = '<span class="dot"></span>서버 연결 안 됨'; });
})();
