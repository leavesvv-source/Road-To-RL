-- Development only: a small fake table for preview_hud.py. No game code.
local function area(cards, y, x0, step)
    for i, c in ipairs(cards) do
        c.T = { x = x0 + (i - 1) * step, y = y, w = 1.95, h = 2.6 }
        c.VT = c.T
    end
    return { cards = cards, highlighted = {}, config = { card_limit = 5 } }
end
local function card(key, front, name, set, cost)
    return { config = { center = { key = key, set = set or 'Default' }, card_key = front }, ability = { set = set or 'Default' },
             facing = 'front', sprite_facing = 'front', cost = cost or 1, sell_cost = 2, children = {}, label = name }
end
local NAMES = { j_a = '蓝图', j_b = '骷髅', j_c = '特技演员', c_x = '力量', p_x = '超级奥秘包', v_x = '导演剪辑版' }
function localize(a) return type(a) == 'table' and NAMES[a.key] or 'ERROR' end

function setup(scene, w, h)
    local unit = h / 1080 * 82
    G = { SETTINGS = {}, STATES = {}, LANG = { font = { file = 'x' } }, TILESIZE = 1, TILESCALE = unit,
          ROOM = { T = { x = (w / unit - 20) / 2, y = 0.6 } }, FUNCS = {},
          GAME = { dollars = 14, blind_on_deck = 'Boss', round_resets = { ante = 4 }, current_round = { reroll_cost = 6, dollars = 9 } } }
    local fronts, hand = { 'S_A', 'H_K', 'D_K', 'C_T', 'S_9', 'H_7', 'D_5', 'C_2' }, {}
    for i, f in ipairs(fronts) do hand[i] = card('c_base', f, f:sub(3) .. ' ' .. f:sub(1, 1)) end
    G.jokers = area({ card('j_a', nil, '蓝图', 'Joker'), card('j_b', nil, '骷髅', 'Joker'), card('j_c', nil, '特技演员', 'Joker') }, 0.3, 3.5, 2.4)
    G.consumeables = area({ card('c_x', nil, '力量', 'Tarot') }, 0.3, 13, 2.2)
    local adv = { jokers = {}, hand = {}, extras = {}, ref = 'x', cmd = 'x' }
    local st = RA.app.state
    local curve = { 1, 1, 1, .97, .93, .87, .82, .74 }
    st.status, st.status_kind, st.phase, st.basis = 'F8 显隐 · F9 单步 · F10 托管', 'idle', 'selecting_hand', 'sim'
    local shown = { G.jokers, G.consumeables }
    if scene == 'shop' or scene == 'outside' then
        st.phase = 'shop'
        G.shop_jokers = area({ card('j_a', nil, '蓝图', 'Joker', 10), card('c_x', nil, '力量', 'Tarot', 3) }, 4.2, 7, 2.6)
        G.shop_vouchers = area({ card('v_x', nil, '导演剪辑版', 'Voucher', 10) }, 7.6, 5, 2.4)
        G.shop_booster = area({ card('p_x', nil, '超级奥秘包', 'Booster', 6) }, 7.6, 10, 2.4)
        shown[3], shown[4], shown[5] = G.shop_jokers, G.shop_vouchers, G.shop_booster
        adv.action, adv.ids = 'BuyCard', { 1 }
        if scene == 'outside' then adv.action, adv.ids, st.basis, curve = 'OpenBooster', { 1 }, 'outside', { 1, 1, 1, .8, .6, .45, .3, .21 } end
    elseif scene == 'pack' then
        st.phase = 'pack_opening'
        G.hand = area(hand, 6.6, 2.4, 1.9)
        G.pack_cards = area({ card('c_x', nil, '力量', 'Tarot'), card('c_x', nil, '力量', 'Tarot') }, 3.4, 7, 2.6)
        shown[3], shown[4] = G.hand, G.pack_cards
        adv.action, adv.ids, adv.targets = 'PickPackCard', { 2, 4, 5 }, { 4, 5 }
    else
        G.hand = area(hand, 8.6, 2.4, 1.9)
        shown[3] = G.hand
        adv.action, adv.ids = 'PlayHand', { 3, 2, 1 }
        if scene == 'auto' then adv.action, adv.ids, st.autoplay, st.status, st.status_kind = 'Discard', { 5, 6, 8 }, true, '托管中 · Esc 停止', 'active' end
        if scene == 'stopped' then adv.jokers = { 2, 1, 3 }; st.status, st.status_kind = '已停：手动停止', 'idle'; curve = { 1, 1, 1, .8, .62, .41, .3, .18 } end
    end
    RA.cfg.state.collapsed = scene == 'folded'
    RA.hud.anim_t = 1.3
    if scene == 'wait' then
        st.status = '推理中…'
    else
        st.suggestion, st.curve = adv, curve
        RA.hud.wr_display, RA.hud.wr_target = curve[8], curve[8]
        if scene ~= 'outside' then RA.hud.delta_val, RA.hud.delta_timer = scene == 'stopped' and -3.0 or 2.1, 2 end
    end
    local out = {}
    for _, a in ipairs(shown) do
        for _, c in ipairs(a.cards) do
            out[#out + 1] = string.format('[%f,%f,%f,%f,"%s",[%s]]', (c.T.x + G.ROOM.T.x) * unit, (c.T.y + G.ROOM.T.y) * unit,
                c.T.w * unit, c.T.h * unit, c.label, a == G.hand and '0.96,0.96,0.93' or '0.80,0.78,0.88')
        end
    end
    return '[' .. table.concat(out, ',') .. ']'
end

function paint() RA.hud.draw(love.graphics) end
