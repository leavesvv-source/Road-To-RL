-- Road to RL Advisor 0.4.2 · "通往底注 8 的夜路" HUD, hotkeys, and safe UI executor.
-- Continues the `do` block opened in public.lua.

-- ---- UI preference persistence (`road-hud.txt`; autoplay is NEVER persisted ON) ----
RA.cfg = {
    FILE = 'road-hud.txt',
    state = {
        x = nil,
        y = nil,
        collapsed = false,
        scale = 1.0,
        visible = true,
    },
}

function RA.cfg.clamp_scale(s)
    s = tonumber(s) or 1.0
    if s ~= s then s = 1.0 end
    if s < 0.75 then s = 0.75 end
    if s > 1.50 then s = 1.50 end
    return math.floor(s * 20 + 0.5) / 20
end

function RA.cfg.load()
    if not (love and love.filesystem and love.filesystem.getInfo and love.filesystem.read) then return end
    local ok, info = pcall(love.filesystem.getInfo, RA.cfg.FILE)
    if not ok or not info or (info.size and info.size > 4096) then return end
    local rok, raw = pcall(love.filesystem.read, RA.cfg.FILE)
    if not rok or type(raw) ~= 'string' then return end
    local loaded = { x = nil, y = nil, collapsed = false, scale = 1.0, visible = true }
    local parsed_ok = pcall(function()
        for line in raw:gmatch('[^\r\n]+') do
            local k, v = line:match('^([%a_]+)=([^%c]+)$')
            if k == 'x' or k == 'y' then
                local n = tonumber(v)
                if n and n == n and n >= 0 and n < 100000 then loaded[k] = math.floor(n) end
            elseif k == 'collapsed' then
                if v == 'true' or v == 'false' then loaded.collapsed = (v == 'true') end
            elseif k == 'visible' then
                if v == 'true' or v == 'false' then loaded.visible = (v ~= 'false') end
            elseif k == 'scale' then
                local n = tonumber(v)
                if n and n == n and n >= 0.5 and n <= 2.5 then loaded.scale = RA.cfg.clamp_scale(n) end
            end
        end
    end)
    if parsed_ok then
        RA.cfg.state = loaded
    end
end

function RA.cfg.save()
    if not (love and love.filesystem and love.filesystem.write) then return end
    local s = RA.cfg.state
    local lines = {
        'collapsed=' .. tostring(not not s.collapsed),
        'scale=' .. string.format('%.2f', RA.cfg.clamp_scale(s.scale)),
        'visible=' .. tostring(not not s.visible),
    }
    if type(s.x) == 'number' then lines[#lines + 1] = 'x=' .. tostring(math.floor(s.x)) end
    if type(s.y) == 'number' then lines[#lines + 1] = 'y=' .. tostring(math.floor(s.y)) end
    pcall(love.filesystem.write, RA.cfg.FILE, table.concat(lines, '\n') .. '\n')
end

-- ---- Which of the two bundled models answers (`road-model.txt`, also written by Switch-Model) ----
RA.model = {
    FILE = 'road-model.txt',
    LABEL = { single = '单权重', average = '平均权重' },
    choice = 'single',
}

-- No file means the default. A file that is just being written, or holds anything else, changes nothing.
function RA.model.read()
    if not (love and love.filesystem and love.filesystem.getInfo and love.filesystem.read) then return RA.model.choice end
    local ok, info = pcall(love.filesystem.getInfo, RA.model.FILE)
    if ok and not info then return 'single' end
    if not ok or (info.size and info.size > 64) then return RA.model.choice end
    local rok, raw = pcall(love.filesystem.read, RA.model.FILE)
    local name = rok and type(raw) == 'string' and raw:match('^(%a+)%s*$')
    return name and RA.model.LABEL[name] and name or RA.model.choice
end

function RA.model.write(name)
    local ok, done = pcall(love.filesystem.write, RA.model.FILE, name .. '\n')
    return ok and done ~= false
end

-- ---- Chinese display formatting ----
local SUIT_MAP = { S = '♠', H = '♥', D = '♦', C = '♣' }
local PHASE_LABEL = {
    selecting_hand = '出牌',
    shop = '商店',
    blind_select = '选盲注',
    round_eval = '结算',
    pack_opening = '开包',
}
local BLIND_LABEL = {
    Small = '小盲注',
    Big = '大盲注',
    Boss = 'Boss 盲注',
}
local ERROR_LABEL = {
    bad_file = '解析失败',
    bad_format = '解析失败',
    stale_ref = '建议已过期',
    bad_win_rate = '胜率字段非法',
    bad_command = '解析失败',
    bad_action = '未知动作',
    bad_indices = '槽位格式错误',
    out_of_range = '槽位越界',
    no_discards = '无剩余弃牌',
    bad_jokers = '小丑调序非法',
    bad_shop_slot = '商品槽位越界',
    wrong_phase = '阶段不匹配',
    cannot_skip_blind = '此盲注不可跳过',
}

local function utf8_chars(s)
    local chars = {}
    local i, len = 1, #s
    while i <= len do
        local b = s:byte(i)
        local n = 1
        if b >= 240 then n = 4
        elseif b >= 224 then n = 3
        elseif b >= 192 then n = 2 end
        chars[#chars + 1] = s:sub(i, math.min(len, i + n - 1))
        i = i + n
    end
    return chars
end

local function utf8_fit(font, text, max_w)
    if not text or text == '' then return '' end
    if not font or max_w <= 0 then return '' end
    if font:getWidth(text) <= max_w then return text end
    local chars = utf8_chars(text)
    local ell = '…'
    local out = ''
    for i = 1, #chars do
        local cand = out .. chars[i]
        if font:getWidth(cand .. ell) > max_w then
            return out .. ell
        end
        out = cand
    end
    return out
end

local function card_short_name(c)
    if not c then return nil end
    if c.facing ~= 'front' or c.sprite_facing == 'back' then return nil end
    local key = c.config and c.config.center and c.config.center.key
    if key == 'm_stone' then return '石牌' end
    if c.config and c.config.card_key then
        local suit, rank = c.config.card_key:match('^([SHDC])_([2-9TJQKA])$')
        if suit and rank then
            return (SUIT_MAP[suit] or suit) .. (rank == 'T' and '10' or rank)
        end
    end
    local set = (c.config and c.config.center and c.config.center.set) or (c.ability and c.ability.set)
    if type(localize) == 'function' and set and type(key) == 'string' and key ~= '' then
        local ok, name = pcall(localize, { type = 'name_text', key = key, set = set })
        if ok and type(name) == 'string' and name ~= '' and name ~= 'ERROR' then
            return name
        end
    end
    return nil
end

local function is_identity_perm(perm)
    for i = 1, #perm do
        if perm[i] ~= i then return false end
    end
    return true
end

local function format_win_rate_hero(wr)
    if type(wr) ~= 'number' or wr ~= wr or wr < 0 or wr > 1 then return '--' end
    -- A game that is not won yet is never shown as certain.
    if wr > 0.99 then return '>99%' end
    if wr < 0.01 then return '<1%' end
    return string.format('%d%%', math.floor(wr * 100 + 0.5))
end

local function card_at(area, slot)
    return area and area.cards and area.cards[slot] or nil
end

local function named(area, slot)
    local c = card_at(area, slot)
    return card_short_name(c) or ('第 ' .. tostring(slot) .. ' 张'), c
end

local function hand_names(slots)
    local names = {}
    for i = 1, #slots do names[i] = card_short_name(card_at(G and G.hand, slots[i])) or ('第' .. tostring(slots[i]) .. '张') end
    return table.concat(names, '  ')
end

local function sort_note(adv)
    if #adv.jokers > 0 and not is_identity_perm(adv.jokers) then
        return '先把小丑牌排成 ' .. table.concat(adv.jokers, ',')
    end
    if #adv.hand > 0 and not is_identity_perm(adv.hand) then return '先按路牌顺序排手牌' end
    return nil
end

local function format_advice(adv)
    if not adv then return '', '', '' end
    local a = adv.action
    if a == 'UseConsumable' or a == 'PickPackCard' or a == 'BuyAndUse' then
        local area = (a == 'UseConsumable' and G.consumeables) or (a == 'PickPackCard' and G.pack_cards) or G.shop_jokers
        local name, c = named(area, adv.ids[1])
        local sub = #adv.targets > 0 and ('目标 ' .. hand_names(adv.targets)) or (sort_note(adv) or '')
        if a == 'UseConsumable' then return '使用', '用 ' .. name, sub end
        if a == 'PickPackCard' then return '选牌', '拿 ' .. name, sub end
        return '买并用', '买来就用 ' .. name .. (c and c.cost and (' $' .. tostring(c.cost)) or ''), sub
    elseif a == 'SellJoker' or a == 'SellConsumable' then
        local name, c = named((a == 'SellJoker') and G.jokers or G.consumeables, adv.ids[1])
        return '出售', '卖 ' .. name .. (c and c.sell_cost and (' +$' .. tostring(c.sell_cost)) or ''),
            '第 ' .. tostring(adv.ids[1]) .. ((a == 'SellJoker') and ' 张小丑牌' or ' 张消耗牌')
    elseif a == 'SkipPack' then
        return '跳过', '跳过这个补充包', ''
    elseif a == 'RerollBoss' then
        return '换 Boss', '重掷 Boss 盲注 $10', ''
    end
    if a == 'Skip' then
        return '停止', '暂不支持此局面', ''
    elseif a == 'PlayHand' or a == 'Discard' then
        local is_play = (a == 'PlayHand')
        local badge = is_play and '出牌' or '弃牌'
        return badge, hand_names(adv.ids), sort_note(adv) or ('左起第 ' .. table.concat(adv.ids, ' ') .. ' 张')
    elseif a == 'BuyCard' then
        local slot = adv.ids[1]
        local c = G and G.shop_jokers and G.shop_jokers.cards and G.shop_jokers.cards[slot]
        local nm = card_short_name(c)
        local cost = c and type(c.cost) == 'number' and (' $' .. tostring(c.cost)) or ''
        local text = '买第 ' .. tostring(slot) .. ' 张' .. (nm and (' ' .. nm) or '') .. cost
        return '购买', text, ''
    elseif a == 'BuyVoucher' then
        local slot = adv.ids[1]
        local c = G and G.shop_vouchers and G.shop_vouchers.cards and G.shop_vouchers.cards[slot]
        local nm = card_short_name(c)
        local cost = c and type(c.cost) == 'number' and (' $' .. tostring(c.cost)) or ''
        local text = '买第 ' .. tostring(slot) .. ' 张' .. (nm and (' ' .. nm) or '') .. cost
        return '兑换', text, '优惠券'
    elseif a == 'OpenBooster' then
        local slot = adv.ids[1]
        local c = G and G.shop_booster and G.shop_booster.cards and G.shop_booster.cards[slot]
        local nm = card_short_name(c)
        local cost = c and type(c.cost) == 'number' and (' $' .. tostring(c.cost)) or ''
        local text = '开第 ' .. tostring(slot) .. ' 个' .. (nm and (' ' .. nm) or '') .. cost
        return '开包', text, ''
    elseif a == 'RerollShop' then
        local cost = G and G.GAME and G.GAME.current_round and G.GAME.current_round.reroll_cost or 0
        return '刷新', '刷新 $' .. tostring(cost), ''
    elseif a == 'NextRound' then
        return '离开', '离开商店', ''
    elseif a == 'SelectBlind' then
        local w = G and G.GAME and G.GAME.blind_on_deck or ''
        return '挑战', '选择 ' .. (BLIND_LABEL[w] or tostring(w)), ''
    elseif a == 'SkipBlind' then
        local w = G and G.GAME and G.GAME.blind_on_deck or ''
        return '跳过', '跳过 ' .. (BLIND_LABEL[w] or tostring(w)), '领取标签'
    elseif a == 'CashOut' then
        local d = G and G.GAME and G.GAME.current_round and G.GAME.current_round.dollars
        local text = (type(d) == 'number') and ('领奖 $' .. tostring(d)) or '结算领奖'
        return '领奖', text, ''
    end
    return '建议', tostring(a), ''
end

RA.fmt = {
    PHASE_LABEL = PHASE_LABEL,
    BLIND_LABEL = BLIND_LABEL,
    ERROR_LABEL = ERROR_LABEL,
    utf8_fit = utf8_fit,
    card_short_name = card_short_name,
    is_identity_perm = is_identity_perm,
    format_win_rate_hero = format_win_rate_hero,
    format_advice = format_advice,
}

-- ---- Safe UI-based executor: the game's own buttons, one action per snapshot ----
RA.exec = {
    LOCK_TIMEOUT = 8.0,  -- Stop autoplay after 8s if snapshot unchanged; never retry
    MAX_SORTS = 2,       -- Rearrangements in a row before a person has to look
    pending = nil,       -- {adv, ref, mode, timer, wait_vis, preview_delay, ...}
    lock_ref = nil,      -- snapshot string that already executed an action
    lock_cmd = nil,      -- exact command line 2 executed for lock_ref
    lock_elapsed = 0,
    cooldown = 0,
    sorts = 0,
    last_error = nil,
}

local function run_safe_validator(el)
    if not (el and el.config and type(el.config.func) == 'string') then return end
    if not RA.SAFE_VALIDATORS[el.config.func] then return end
    if G and G.FUNCS and type(G.FUNCS[el.config.func]) == 'function' then
        pcall(G.FUNCS[el.config.func], el)
    end
end

local function is_clickable(el, expected_btn)
    if not (el and el.config and type(el.click) == 'function') then return false, '找不到按钮' end
    if el.config.button ~= expected_btn then return false, '按钮不可用' end
    if el.disable_button then return false, '按钮已禁用' end
    if el.under_overlay then return false, '菜单遮挡' end
    if not (el.states and el.states.visible) then return false, '按钮未显示' end
    return true
end

local stable_card = RA.public.stable_card

local function check_affordable(cost)
    cost = cost or 0
    if cost <= 0 then return true end
    local dollars = G and G.GAME and G.GAME.dollars or 0
    local bankrupt_at = G and G.GAME and G.GAME.bankrupt_at or 0
    return cost <= (dollars - bankrupt_at)
end

local function has_room(area, card)
    local extra = (card.edition and card.edition.negative) and 1 or 0
    local limit = (area and area.config and area.config.card_limit or 0) + extra
    return (area and area.cards and #area.cards or 0) < limit
end

local function check_buy_space(card)
    if not (card and card.ability) then return false end
    local set = card.ability.set
    if set == 'Voucher' or set == 'Enhanced' or set == 'Default' then return true end
    if set == 'Joker' then return has_room(G.jokers, card) end
    if card.ability.consumeable then return has_room(G.consumeables, card) end
    return false
end

local function exact_highlight_match(area, target_set, expected_count)
    if not (area and type(area.highlighted) == 'table') then return false end
    if #area.highlighted ~= expected_count then return false end
    local seen = {}
    for i = 1, #area.highlighted do
        local c = area.highlighted[i]
        if not target_set[c] or seen[c] then return false end
        seen[c] = true
    end
    return true
end

local function clear_highlights(area)
    if area and type(area.unhighlight_all) == 'function' then area:unhighlight_all() end
end

-- Clear the hand, select the wanted cards one by one, then require exactly this selection.
local function select_hand(cards)
    local set = {}
    for i = 1, #cards do set[cards[i]] = true end
    if not (G.hand and G.hand.cards) then return #cards == 0 end
    clear_highlights(G.hand)
    local on = {}
    for _, c in ipairs(G.hand.highlighted or {}) do on[c] = true end  -- A forced card stays selected
    for i = 1, #cards do if not on[cards[i]] then G.hand:add_to_highlighted(cards[i], true) end end
    return exact_highlight_match(G.hand, set, #cards)
end

-- Put an area into the wanted order the way the game's sort buttons do: reorder, then let the area lay itself out.
local function arrange(area, order)
    if not (area and area.cards and #area.cards == #order) then return false end
    local want = {}
    for i = 1, #order do want[i] = area.cards[order[i]] end
    for i = 1, #want do if not stable_card(want[i]) then return false end end
    for i = 1, #want do area.cards[i] = want[i] end
    if type(area.set_ranks) == 'function' then area:set_ranks() end
    if type(area.align_cards) == 'function' then area:align_cards() end
    -- Pinned jokers go back to their place. Then the order cannot be reached.
    for i = 1, #want do if area.cards[i] ~= want[i] then return false end end
    return true
end

-- What has to be moved before the action itself, or nil.
local function wanted_sort(adv)
    if #adv.jokers > 0 and not is_identity_perm(adv.jokers) then return G.jokers, adv.jokers, '小丑牌' end
    if #adv.hand > 0 and not is_identity_perm(adv.hand) then return G.hand, adv.hand, '手牌' end
    if adv.action == 'PlayHand' and #adv.hand == 0 then
        for i = 2, #adv.ids do
            if adv.ids[i] < adv.ids[i - 1] then
                -- Older replies list the scoring order only. Put these cards first, in that order.
                local order, used = {}, {}
                for k = 1, #adv.ids do order[k] = adv.ids[k]; used[adv.ids[k]] = true end
                for k = 1, #G.hand.cards do if not used[k] then order[#order + 1] = k end end
                return G.hand, order, '手牌'
            end
        end
    end
    return nil
end

function RA.exec.clear_pending()
    RA.exec.pending = nil
end

function RA.exec.reset_lock()
    RA.exec.lock_ref = nil
    RA.exec.lock_cmd = nil
    RA.exec.lock_elapsed = 0
end

function RA.exec.is_locked_ref(ref)
    return RA.exec.lock_ref ~= nil and RA.exec.lock_ref == ref
end

function RA.exec.is_busy()
    return RA.exec.pending ~= nil or RA.exec.lock_ref ~= nil
end

-- Every action on one card: where the card lies, which attached button is pressed and what that button calls.
local CARD_ACTIONS = {
    BuyCard = { area = function() return G.shop_jokers end, child = 'buy_button', button = 'buy_from_shop', pay = true, room = true },
    BuyVoucher = { area = function() return G.shop_vouchers end, child = 'buy_button', button = 'use_card', pay = true },
    OpenBooster = { area = function() return G.shop_booster end, child = 'buy_button', button = 'use_card', pay = true },
    BuyAndUse = { area = function() return G.shop_jokers end, child = 'buy_and_use_button', button = 'buy_from_shop', pay = true,
                  funcs = { can_buy_and_use = true } },
    UseConsumable = { area = function() return G.consumeables end, child = 'use_button', button = 'use_card',
                      funcs = { can_use_consumeable = true } },
    PickPackCard = { area = function() return G.pack_cards end, child = 'use_button', button = 'use_card',
                     funcs = { can_use_consumeable = true, can_select_card = true } },
    SellJoker = { area = function() return G.jokers end, child = 'use_button', button = 'sell_card', funcs = { can_sell_card = true } },
    SellConsumable = { area = function() return G.consumeables end, child = 'use_button', button = 'sell_card', funcs = { can_sell_card = true } },
}
-- Actions on a button of the screen itself.
local SCREEN_ACTIONS = {
    PlayHand = { find = RA.ui.find_play_button, button = 'play_cards_from_highlighted' },
    Discard = { find = RA.ui.find_discard_button, button = 'discard_cards_from_highlighted' },
    RerollShop = { find = RA.ui.find_reroll_button, button = 'reroll_shop' },
    NextRound = { find = RA.ui.find_next_round_button, button = 'toggle_shop' },
    SelectBlind = { find = function() return RA.ui.find_select_blind_button(G.GAME.blind_on_deck) end, button = 'select_blind' },
    SkipBlind = { find = function() return RA.ui.find_skip_blind_button(G.GAME.blind_on_deck) end, button = 'skip_blind' },
    RerollBoss = { find = RA.ui.find_reroll_boss_button, button = 'reroll_boss' },
    CashOut = { find = RA.ui.find_cash_out_button, button = 'cash_out' },
    SkipPack = { find = RA.ui.find_skip_pack_button, button = 'skip_booster' },
}
RA.exec.CARD_ACTIONS, RA.exec.SCREEN_ACTIONS = CARD_ACTIONS, SCREEN_ACTIONS

local function hand_cards(slots)
    local cards = {}
    for i = 1, #slots do
        local c = G.hand and G.hand.cards and G.hand.cards[slots[i]]
        if not stable_card(c) then return nil end
        cards[i] = c
    end
    return cards
end

function RA.exec.begin(adv, mode)
    if not adv then return false, '无有效建议' end
    if adv.unsupported or adv.action == 'Skip' then return false, '不支持此局面' end
    if RA.exec.pending then return false, '上一动作执行中' end
    -- Strict rule: at most ONE action per exact snapshot until a new snapshot appears
    if RA.exec.is_locked_ref(adv.ref) then return false, '此快照已执行过' end

    -- Re-generate snapshot in the same frame and compare byte-for-byte
    local cur, cur_phase = RA.public.snapshot()
    if not cur or cur ~= adv.ref or cur_phase ~= adv.phase then
        return false, '建议已过期'
    end

    local auto = (mode == 'auto')
    local p = { adv = adv, ref = adv.ref, mode = mode or 'single', timer = 0, wait_vis = 0, preview_delay = auto and 0.18 or 0 }
    local a = adv.action
    local area, order, what = wanted_sort(adv)
    if area then
        if RA.exec.sorts >= RA.exec.MAX_SORTS then
            return false, '请先按 ' .. table.concat(order, ',') .. ' 调整' .. what
        end
        p.sort_area, p.sort_order, p.sort_what = area, order, what
    elseif a == 'PlayHand' or a == 'Discard' then
        p.cards = hand_cards(adv.ids)
        if not p.cards then return false, '目标手牌正在变化或已移除' end
        if not select_hand(p.cards) then return false, '选中牌集合与建议不符' end
        p.preview_delay = auto and 0.18 or 0.06
    elseif CARD_ACTIONS[a] then
        local spec = CARD_ACTIONS[a]
        p.area = spec.area()
        p.card = p.area and p.area.cards and p.area.cards[adv.ids[1]]
        if not stable_card(p.card) then return false, '目标牌正在变化或已移除' end
        if spec.pay and not check_affordable(p.card.cost) then return false, '金币不足' end
        if spec.room and not check_buy_space(p.card) then return false, '没有空位' end
        if a == 'PickPackCard' and p.card.ability and p.card.ability.set == 'Joker' and not has_room(G.jokers, p.card) then
            return false, '没有空位'
        end
        if (a == 'SellJoker' or a == 'SellConsumable') and p.card.ability and p.card.ability.eternal then
            return false, '永恒牌不能出售'
        end
        p.cards = hand_cards(adv.targets or {})
        if not p.cards then return false, '目标手牌正在变化或已移除' end
        if #p.cards > 0 then
            if not select_hand(p.cards) then return false, '选中牌集合与建议不符' end
        else
            clear_highlights(G.hand)
        end
        for _, other in ipairs({ G.shop_jokers or false, G.shop_vouchers or false, G.shop_booster or false,
                                 G.jokers or false, G.consumeables or false, G.pack_cards or false }) do
            if other then clear_highlights(other) end
        end
        p.area:add_to_highlighted(p.card, true)
        p.preview_delay = auto and 0.16 or 0.04
    elseif a == 'RerollShop' then
        if not check_affordable(G.GAME.current_round.reroll_cost) then return false, '金币不足' end
    elseif not SCREEN_ACTIONS[a] then
        return false, '未知动作'
    end

    RA.exec.pending = p
    RA.exec.last_error = nil
    return true
end

local function commit_pending(p)
    -- Same-frame re-check right before invoking game UI button
    local cur, cur_phase = RA.public.snapshot()
    if not cur or cur ~= p.ref or cur_phase ~= p.adv.phase then
        return 'fail', '建议已过期'
    end
    local adv = p.adv
    local a = adv.action

    if p.sort_area then
        if not arrange(p.sort_area, p.sort_order) then
            return 'fail', '请先按 ' .. table.concat(p.sort_order, ',') .. ' 调整' .. p.sort_what
        end
        return 'sorted'
    end

    local btn, expected
    if CARD_ACTIONS[a] then
        local spec = CARD_ACTIONS[a]
        local card = p.area and p.area.cards and p.area.cards[adv.ids[1]]
        if card ~= p.card or not stable_card(card) then return 'fail', '目标牌已变化' end
        if spec.pay and not check_affordable(card.cost) then return 'fail', '金币不足' end
        if spec.room and not check_buy_space(card) then return 'fail', '没有空位' end
        local box = card.children and card.children[spec.child]
        btn = spec.funcs and RA.ui.find_card_button(card, spec.child, spec.funcs) or (not spec.funcs and box and box.UIRoot) or nil
        expected = spec.button
    else
        btn, expected = SCREEN_ACTIONS[a].find(), SCREEN_ACTIONS[a].button
        if a == 'RerollShop' and not check_affordable(G.GAME.current_round.reroll_cost) then return 'fail', '金币不足' end
    end
    if p.cards and #p.cards > 0 then
        local slots = CARD_ACTIONS[a] and adv.targets or adv.ids
        for i = 1, #slots do
            if G.hand.cards[slots[i]] ~= p.cards[i] or not stable_card(p.cards[i]) then return 'fail', '手牌已变化' end
        end
        if not select_hand(p.cards) then return 'fail', '选中牌集合与建议不符' end
    end

    run_safe_validator(btn)
    -- A button that was only just attached to the card may need a few frames.
    if CARD_ACTIONS[a] and p.wait_vis < 0.6 and not (btn and btn.states and btn.states.visible) then return 'wait' end
    local ok, err = is_clickable(btn, expected)
    if not ok then return 'fail', err end
    btn:click()
    return 'done'
end

function RA.exec.tick(dt)
    local p = RA.exec.pending
    if not p then return nil end
    p.timer = p.timer + dt
    if p.timer < p.preview_delay then return nil end
    p.wait_vis = p.wait_vis + dt
    local ok, status, err = pcall(commit_pending, p)
    if not ok then
        RA.exec.pending = nil
        RA.exec.last_error = '内部异常'
        return 'failed', '内部异常'
    end
    if status == 'wait' then return nil end
    RA.exec.pending = nil
    if status == 'done' or status == 'sorted' then
        RA.exec.lock_ref = p.ref
        RA.exec.lock_cmd = p.adv.cmd
        RA.exec.lock_elapsed = 0
        RA.exec.cooldown = 0.35
        RA.exec.sorts = (status == 'sorted') and RA.exec.sorts + 1 or 0
        return (status == 'sorted') and 'sorted' or 'committed', p.adv
    end
    RA.exec.last_error = err
    return 'failed', err
end

-- ---- Palette & night road ----
local FALLBACK_FONTS = {
    'resources/fonts/NotoSansSC-Bold.ttf',
    'resources/fonts/GoNotoCJKCore.ttf',
}

local COLORS = {
    bg = {0.043, 0.071, 0.125, 0.95},       -- #0B1220
    sky = {0.027, 0.047, 0.094, 1.00},
    hill = {0.063, 0.098, 0.169, 1.00},
    ground = {0.090, 0.137, 0.220, 1.00},
    road = {0.165, 0.227, 0.322, 1.00},     -- #2A3A52
    border = {0.22, 0.32, 0.47, 0.90},
    amber = {1.000, 0.784, 0.341, 1.00},    -- #FFC857
    play = {0.369, 0.949, 0.753, 1.00},     -- #5EF2C0
    discard = {1.000, 0.620, 0.361, 1.00},  -- #FF9E5C
    buy = {1.000, 0.843, 0.416, 1.00},      -- #FFD76A
    stop = {1.000, 0.361, 0.424, 1.00},     -- #FF5C6C
    text = {0.941, 0.961, 0.988, 1.00},
    muted = {0.612, 0.690, 0.796, 1.00},
    btn = {0.105, 0.160, 0.248, 1.00},
    btn_dis = {0.070, 0.105, 0.168, 1.00},
    btn_auto = {0.275, 0.215, 0.075, 1.00},
    btn_stop = {0.325, 0.105, 0.135, 1.00},
    ink = {0.04, 0.07, 0.12, 1.00},
}

-- How far the number can be trusted. The worker says which case applies.
local BASIS_LABEL = {
    sim = '预估通关率 · 仅模拟校准',
    raw = '预估通关率 · 未校准',
    outside = '训练外牌组 · 仅供参考',
}

RA.hud = {
    fonts = nil,         -- {big, main, sm, xs, px, path}
    drag = nil,          -- {ox, oy, sx, sy, moved, click_btn}
    last_layout = nil,
    anim_t = 0,
    -- Smooth 0.4s rolling win-rate animation & same-run delta badge
    wr_target = nil,
    wr_display = nil,
    wr_from = nil,
    wr_anim = 1.0,
    wr_last_settled = nil,
    delta_val = nil,     -- percentage points, e.g. +2.1 or -3.0
    delta_timer = 0,
}

local function reset_win_rate_anim()
    local h = RA.hud
    h.wr_target = nil
    h.wr_display = nil
    h.wr_from = nil
    h.wr_anim = 1.0
    h.wr_last_settled = nil
    h.delta_val = nil
    h.delta_timer = 0
    RA.app.state.last_curve = nil
end

local function on_new_win_rate(wr)
    local h = RA.hud
    if type(wr) ~= 'number' then
        h.wr_target = nil
        h.wr_display = nil
        h.wr_from = nil
        h.wr_anim = 1.0
        return
    end
    if h.wr_target == wr then return end
    if h.wr_last_settled ~= nil then
        local diff = (wr - h.wr_last_settled) * 100
        if math.abs(diff) >= 0.05 then
            h.delta_val = diff
            h.delta_timer = 2.8
        end
    end
    h.wr_from = (h.wr_display ~= nil) and h.wr_display or (h.wr_last_settled or wr)
    h.wr_target = wr
    h.wr_last_settled = wr
    h.wr_anim = (h.wr_from == wr) and 1.0 or 0.0
end

local function tick_hud_anim(dt)
    local h = RA.hud
    h.anim_t = h.anim_t + dt
    if h.wr_target ~= nil and h.wr_anim < 1.0 then
        h.wr_anim = math.min(1.0, h.wr_anim + dt / 0.4)
        local t = 1 - (1 - h.wr_anim) * (1 - h.wr_anim) * (1 - h.wr_anim)
        h.wr_display = h.wr_from + (h.wr_target - h.wr_from) * t
    elseif h.wr_target ~= nil then
        h.wr_display = h.wr_target
    end
    if h.delta_timer > 0 then
        h.delta_timer = math.max(0, h.delta_timer - dt)
        if h.delta_timer == 0 then h.delta_val = nil end
    end
end

local function pick_font_path()
    if G and G.LANG and G.LANG.font and type(G.LANG.font.file) == 'string' and G.LANG.font.file ~= '' then
        return G.LANG.font.file
    end
    return FALLBACK_FONTS[1]
end

-- The panel speaks Chinese, but the game may run in a language whose font has no Chinese characters.
local function speaks_chinese(font)
    if type(font.hasGlyphs) ~= 'function' then return true end
    local ok, has = pcall(font.hasGlyphs, font, '预估通关率托管')
    return not ok or has
end

local function load_fonts(lg, px)
    local want_path = pick_font_path()
    local cur = RA.hud.fonts
    if cur and cur.px == px and cur.req_path == want_path then
        return cur
    end
    local candidates = { want_path }
    for i = 1, #FALLBACK_FONTS do
        if FALLBACK_FONTS[i] ~= want_path then candidates[#candidates + 1] = FALLBACK_FONTS[i] end
    end
    local sizes = {
        big = math.floor(px * 2.5), main = math.floor(px * 1.12),
        sm = math.max(13, math.floor(px * 0.90)), xs = math.max(12, math.floor(px * 0.76)),
    }
    local function load_all(path)
        local set = {}
        for name, size in pairs(sizes) do
            local ok, f
            if path then ok, f = pcall(lg.newFont, path, size) else ok, f = pcall(lg.newFont, size) end
            if not ok or not f then return nil end
            set[name] = f
        end
        return set
    end
    local chosen
    for i = 1, #candidates do
        local set = load_all(candidates[i])
        if set and speaks_chinese(set.main) then
            chosen = set
            chosen.path = candidates[i]
            break
        end
    end
    if not chosen then
        chosen = load_all(nil) or { big = lg.getFont(), main = lg.getFont(), sm = lg.getFont(), xs = lg.getFont() }
        chosen.path = 'default'
    end
    chosen.req_path, chosen.px = want_path, px
    RA.hud.fonts = chosen
    return chosen
end

local function clamp(v, lo, hi)
    if hi < lo then return lo end
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function point_in(rect, x, y)
    return rect and x >= rect.x and x <= rect.x + rect.w and y >= rect.y and y <= rect.y + rect.h
end

local ACTION_COLOR = {
    PlayHand = 'play', Discard = 'discard', BuyCard = 'buy', BuyVoucher = 'buy', OpenBooster = 'buy', BuyAndUse = 'buy',
    CashOut = 'buy', SkipBlind = 'amber', RerollShop = 'amber', RerollBoss = 'amber', SelectBlind = 'amber',
    NextRound = 'muted', UseConsumable = 'play', PickPackCard = 'play', SkipPack = 'muted',
    SellJoker = 'discard', SellConsumable = 'discard', Skip = 'stop',
}

local function action_color(adv, status_kind)
    if status_kind == 'error' or status_kind == 'offline' then return COLORS.stop end
    return adv and COLORS[ACTION_COLOR[adv.action] or 'muted'] or COLORS.amber
end

local function curve_color(p)
    if p >= 0.65 then return COLORS.play end
    if p >= 0.35 then return COLORS.amber end
    return COLORS.stop
end

local function tint(lg, c, a) lg.setColor(c[1], c[2], c[3], a) end

-- All geometry derives strictly from window height `h` + user scale (works on 16:9 & 21:9)
function RA.hud.layout(w, h)
    local scale = RA.cfg.clamp_scale(RA.cfg.state.scale)
    local px = math.max(12, math.floor(h / 54 * scale))
    local margin = math.max(8, math.floor(px * 0.6))
    local pad = math.max(7, math.floor(px * 0.65))
    local collapsed = RA.cfg.state.collapsed

    local pw, ph
    if collapsed then
        pw = math.floor(px * 10.5)
        ph = math.floor(px * 2.4)
    else
        pw = math.floor(px * 23.5)
        ph = math.floor(px * 15.7)
    end
    pw = math.min(pw, w - margin * 2)

    local x = RA.cfg.state.x
    local y = RA.cfg.state.y
    -- Right edge between the consumables and the deck, where the table is usually empty.
    if type(x) ~= 'number' then x = w - pw - margin end
    if type(y) ~= 'number' then y = math.floor(h * 0.30) end
    x = clamp(math.floor(x), margin, w - pw - margin)
    y = clamp(math.floor(y), margin, h - ph - margin)

    local header_h = collapsed and ph or math.floor(px * 1.95)
    local bsz = math.floor(px * 1.35)
    local by = y + math.floor((header_h - bsz) / 2)
    local right = x + pw - pad
    local btns = {}

    btns.collapse = { id = 'collapse', x = right - bsz, y = by, w = bsz, h = bsz, icon = collapsed and 'open' or 'fold' }
    if not collapsed then
        right = btns.collapse.x - math.floor(pad * 0.4)
        btns.scale_up = { id = 'scale_up', x = right - bsz, y = by, w = bsz, h = bsz, icon = 'plus' }
        right = btns.scale_up.x - math.floor(pad * 0.4)
        btns.scale_dn = { id = 'scale_dn', x = right - bsz, y = by, w = bsz, h = bsz, icon = 'minus' }

        local foot_h = math.floor(px * 1.95)
        local fy = y + ph - pad - foot_h
        local gap = math.floor(pad * 0.7)
        local iw = pw - pad * 2
        local bw = math.floor((iw - gap * 2) / 3)
        btns.step = { id = 'step', x = x + pad, y = fy, w = bw, h = foot_h, label = '单步', key = 'F9' }
        btns.auto = { id = 'auto', x = x + pad + bw + gap, y = fy, w = bw, h = foot_h, label = '托管', key = 'F10' }
        btns.stop = { id = 'stop', x = x + pad + (bw + gap) * 2, y = fy, w = iw - (bw + gap) * 2, h = foot_h, label = '停止', key = 'Esc' }
        -- The model in use, at the right end of the status line. A click changes it.
        local mw, mh = math.floor(px * 6.3), math.floor(px * 1.3)
        btns.model = { id = 'model', x = x + pw - pad - mw, y = fy - mh - math.floor(px * 0.22), w = mw, h = mh,
                       label = RA.model.LABEL[RA.model.choice], key = 'F7' }
    end

    local lay = {
        w = w, h = h, x = x, y = y, pw = pw, ph = ph,
        px = px, pad = pad, margin = margin,
        header_h = header_h, collapsed = collapsed,
        panel = { x = x, y = y, w = pw, h = ph },
        header = { x = x, y = y, w = pw, h = header_h },
        btns = btns,
    }
    RA.hud.last_layout = lay
    return lay
end

local function current_progress()
    local ante = 1
    local slot = 1 -- 1=Small, 2=Big, 3=Boss
    local b = G and G.GAME and G.GAME.round_resets
    if b and type(b.ante) == 'number' then
        ante = math.max(1, math.min(8, math.floor(b.ante)))
    end
    local w = G and G.GAME and G.GAME.blind_on_deck
    if w == 'Big' then slot = 2
    elseif w == 'Boss' then slot = 3
    else slot = 1 end
    return ante, slot
end

-- Height of the road at t antes from the start: the chance to get that far. Level ground up to the car.
local function road_height(t, now, ante, curve)
    if t <= now then return 1 end
    if not curve then return 1 end
    local a = math.min(8, math.ceil(t))
    local from_t, from_p = a - 1, curve[a - 1] or 1
    if a <= ante then from_t, from_p = now, 1 end
    local k = clamp((t - from_t) / math.max(0.05, a - from_t), 0, 1)
    k = k * k * (3 - 2 * k)
    return from_p + ((curve[a] or 0) - from_p) * k
end
RA.hud.road_height = road_height

local STARS = { .06,.20, .13,.46, .21,.14, .29,.34, .38,.12, .46,.28, .55,.10, .63,.38, .71,.18, .79,.08, .86,.42, .95,.24 }

local function draw_scene(lg, fonts, x, y, w, h, px, autoplay, curve)
    local ante, slot = current_progress()
    local now = (ante - 1) + (slot - 0.5) / 3
    local t_anim = RA.hud.anim_t
    local label_h = fonts.xs:getHeight()
    local ground_y = y + h - label_h - px * 0.12
    local top_y = y + px * 1.45
    local low_y = ground_y - label_h - px * 0.35   -- The chances stand below the lowest point of the road
    local x0, x1 = x + px * 0.8, x + w - px * 1.25
    local function at(t)
        return x0 + (x1 - x0) * t / 8, top_y + (low_y - top_y) * (1 - road_height(t, now, ante, curve))
    end

    lg.setColor(COLORS.sky)
    lg.rectangle('fill', x, y, w, h, px * 0.4)
    for i = 1, #STARS, 2 do
        tint(lg, COLORS.text, 0.25 + 0.30 * (0.5 + 0.5 * math.sin(t_anim * 0.9 + i * 1.7)))
        lg.circle('fill', x + w * STARS[i], y + h * 0.62 * STARS[i + 1], math.max(0.7, px * 0.045))
    end

    -- Far hills, the slope below the road in strips, then the asphalt itself.
    local steps = 48
    local ax, ay
    lg.setColor(COLORS.hill)
    for i = 1, steps do
        local a, b = (i - 1) / steps, i / steps
        local ha = 0.36 + 0.10 * math.sin(a * 9.0 + 0.6) + 0.05 * math.sin(a * 23.0)
        local hb = 0.36 + 0.10 * math.sin(b * 9.0 + 0.6) + 0.05 * math.sin(b * 23.0)
        lg.polygon('fill', x + w * a, y + h * ha, x + w * b, y + h * hb, x + w * b, ground_y, x + w * a, ground_y)
    end
    lg.setColor(COLORS.ground)
    ax, ay = at(0)
    for i = 1, steps do
        local bx, by = at(8 * i / steps)
        lg.polygon('fill', ax, ay, bx, by, bx, ground_y, ax, ground_y)
        ax, ay = bx, by
    end
    local road_w = math.max(4, px * 0.42)
    ax, ay = at(0)
    for i = 1, steps do
        local t = 8 * i / steps
        local bx, by = at(t)
        if t <= now then
            lg.setColor(COLORS.play)
        elseif curve then
            tint(lg, curve_color(curve[math.min(8, math.ceil(t))] or 0), 0.95)
        else
            lg.setColor(COLORS.road)
        end
        lg.setLineWidth(road_w)
        lg.line(ax, ay, bx, by)
        lg.circle('fill', bx, by, road_w * 0.5)
        ax, ay = bx, by
    end
    -- Lane marks. They run toward the goal while autoplay drives.
    lg.setLineWidth(math.max(1, px * 0.09))
    tint(lg, autoplay and COLORS.text or COLORS.ink, autoplay and 0.95 or 0.55)
    local shift = autoplay and (t_anim * 0.5) % 0.25 or 0
    local t = shift
    while t < 8 do
        local e = math.min(8, t + 0.11)
        local px1, py1 = at(t)
        local px2, py2 = at(e)
        lg.line(px1, py1, px2, py2)
        t = t + 0.25
    end

    -- Three blinds per ante, the boss as the larger one. Ante numbers below.
    lg.setFont(fonts.xs)
    for a = 1, 8 do
        for s = 1, 3 do
            local tt = (a - 1) + (s - 0.5) / 3
            local mx, my = at(tt)
            lg.setColor((tt < now) and COLORS.ink or COLORS.text)
            lg.circle('fill', mx, my - road_w * 0.95, (s == 3) and px * 0.13 or px * 0.07)
        end
        local label = tostring(a)
        local cx = x0 + (x1 - x0) * (a - 0.5) / 8
        lg.setColor((a == ante) and COLORS.amber or ((a < ante) and COLORS.play or COLORS.muted))
        lg.print(label, cx - fonts.xs:getWidth(label) * 0.5, y + h - label_h)
        -- The chance to clear this ante, under its stretch of road.
        if curve and a >= ante then
            local chance = tostring(math.min(99, math.floor(curve[a] * 100 + 0.5)))
            lg.setColor(curve_color(curve[a]))
            lg.print(chance, cx - fonts.xs:getWidth(chance) * 0.5, ground_y - label_h)
        end
    end

    -- Goal flag.
    local gx, gy = at(8)
    local pole = px * 1.25
    lg.setColor(COLORS.text)
    lg.setLineWidth(math.max(1, px * 0.1))
    lg.line(gx, gy, gx, gy - pole)
    lg.setColor(COLORS.amber)
    local wave = math.sin(t_anim * 2.4) * px * 0.07
    lg.polygon('fill', gx, gy - pole, gx + px * 0.85, gy - pole * 0.78 + wave, gx, gy - pole * 0.52)

    -- The car and its headlights.
    local cx, cy = at(now)
    local pulse = 0.5 + 0.5 * math.sin(t_anim * (autoplay and 6.0 or 2.6))
    local reach = px * 3.0
    cy = cy - road_w * 0.5
    tint(lg, COLORS.amber, 0.13 + 0.09 * pulse)
    lg.polygon('fill', cx + px * 0.5, cy - px * 0.42, cx + reach, cy - px * 0.95, cx + reach, cy + px * 0.25)
    tint(lg, COLORS.amber, 0.20 + 0.10 * pulse)
    lg.polygon('fill', cx + px * 0.5, cy - px * 0.40, cx + reach * 0.6, cy - px * 0.62, cx + reach * 0.6, cy - px * 0.02)
    lg.setColor(COLORS.text)
    lg.rectangle('fill', cx - px * 0.62, cy - px * 0.58, px * 1.2, px * 0.42, px * 0.12)
    lg.polygon('fill', cx - px * 0.40, cy - px * 0.55, cx - px * 0.24, cy - px * 0.92, cx + px * 0.16, cy - px * 0.92, cx + px * 0.34, cy - px * 0.55)
    lg.setColor(COLORS.ink)
    lg.circle('fill', cx - px * 0.32, cy - px * 0.14, px * 0.17)
    lg.circle('fill', cx + px * 0.30, cy - px * 0.14, px * 0.17)
    lg.setColor(COLORS.amber)
    lg.circle('fill', cx + px * 0.56, cy - px * 0.40, px * 0.12)
end

local function world_rect(obj)
    if not (obj and obj.VT and G and G.TILESIZE and G.TILESCALE and G.ROOM and G.ROOM.T) then
        return nil
    end
    local scale = G.TILESIZE * G.TILESCALE
    local ox = (obj.container and obj.container.T and obj.container.T.x) or G.ROOM.T.x
    local oy = (obj.container and obj.container.T and obj.container.T.y) or G.ROOM.T.y
    local t = obj.VT
    if not (t.x and t.y and t.w and t.h) then return nil end
    return (t.x + ox) * scale, (t.y + oy) * scale, t.w * scale, t.h * scale
end

-- A small plate beside the card. It moves to the other side when it would leave the screen.
local function draw_plate(lg, font, cx, y, color, text, px)
    local tw, th = font:getWidth(text), font:getHeight()
    local bh = math.max(th * 1.02, px * 1.2)
    local bw = math.max(bh, tw + px * 0.7)
    lg.setColor(COLORS.ink)
    lg.rectangle('fill', cx - bw * 0.5 - 2, y - 2, bw + 4, bh + 4, bh * 0.3)
    lg.setColor(color)
    lg.rectangle('fill', cx - bw * 0.5, y, bw, bh, bh * 0.25)
    lg.setColor(COLORS.ink)
    lg.setFont(font)
    lg.print(text, cx - tw * 0.5, y + (bh - th) * 0.5)
    return bh
end

-- Road sign above a hand card, or below a joker. Rank, suit and price stay visible.
local function draw_road_sign(lg, fonts, card, color, text, px, below)
    local rx, ry, rw, rh = world_rect(card)
    if not rx then return end
    local bh = math.max(fonts.main:getHeight() * 1.02, px * 1.2)
    local gap = px * 0.35
    local edge, y = ry - 2, ry - gap - bh
    if below or y < 2 then edge, y = ry + rh + 2, ry + rh + gap end
    lg.setColor(color)
    lg.setLineWidth(math.max(2, px * 0.16))
    lg.line(rx + rw * 0.08, edge, rx + rw * 0.92, edge)
    draw_plate(lg, fonts.main, rx + rw * 0.5, y, color, text, px)
end

-- Four corners around a target, with one word on a plate.
local function draw_viewfinder(lg, fonts, obj, color, text, px)
    local rx, ry, rw, rh = world_rect(obj)
    if not rx then return end
    local pulse = 0.5 + 0.5 * math.sin(RA.hud.anim_t * 5.0)
    local out = 3 + 2 * pulse
    local x1, y1, x2, y2 = rx - out, ry - out, rx + rw + out, ry + rh + out
    local arm = math.max(8, math.min(rw, rh) * 0.24)
    for pass = 1, 2 do
        if pass == 1 then tint(lg, COLORS.ink, 0.85) else lg.setColor(color) end
        lg.setLineWidth(math.max(2, px * 0.18) + (pass == 1 and 3 or 0))
        lg.line(x1, y1 + arm, x1, y1, x1 + arm, y1)
        lg.line(x2 - arm, y1, x2, y1, x2, y1 + arm)
        lg.line(x1, y2 - arm, x1, y2, x1 + arm, y2)
        lg.line(x2 - arm, y2, x2, y2, x2, y2 - arm)
    end
    local bh = math.max(fonts.sm:getHeight() * 1.02, px * 1.2)
    local y = y1 - bh - 5
    if y < 2 then y = y2 + 5 end
    draw_plate(lg, fonts.sm, rx + rw * 0.5, y, color, text, px)
end

-- Which object a suggestion points at, and the word on its plate.
local MARK = {
    BuyCard = '买', BuyVoucher = '兑换', OpenBooster = '开包', BuyAndUse = '买并用', UseConsumable = '用', PickPackCard = '拿',
    SellJoker = '卖', SellConsumable = '卖', RerollShop = '刷新', NextRound = '离开', SelectBlind = '挑战', SkipBlind = '跳过',
    RerollBoss = '换 Boss', CashOut = '领奖', SkipPack = '跳过',
}

local function draw_highlights(lg, fonts, adv, px)
    if not adv or adv.unsupported then return end
    local a, color = adv.action, action_color(adv)
    local hand = G.hand and G.hand.cards or {}
    if a == 'PlayHand' or a == 'Discard' then
        for i = 1, #adv.ids do
            draw_road_sign(lg, fonts, hand[adv.ids[i]], color, (a == 'PlayHand') and tostring(i) or '弃', px)
        end
    elseif RA.exec.CARD_ACTIONS[a] then
        local area = RA.exec.CARD_ACTIONS[a].area()
        draw_viewfinder(lg, fonts, area and area.cards and area.cards[adv.ids[1]], color, MARK[a], px)
        for i = 1, #(adv.targets or {}) do draw_road_sign(lg, fonts, hand[adv.targets[i]], color, '目标', px) end
    elseif RA.exec.SCREEN_ACTIONS[a] then
        draw_viewfinder(lg, fonts, RA.exec.SCREEN_ACTIONS[a].find(), color, MARK[a], px)
    end
    if #adv.jokers > 0 and G.jokers and G.jokers.cards then
        for new_pos = 1, #adv.jokers do
            if adv.jokers[new_pos] ~= new_pos then
                draw_road_sign(lg, fonts, G.jokers.cards[adv.jokers[new_pos]], COLORS.amber, '移到 ' .. tostring(new_pos), px, true)
            end
        end
    end
end

-- Icons are drawn, not typed, so no font can miss them.
local function draw_icon(lg, r, icon, color)
    local cx, cy, k = r.x + r.w * 0.5, r.y + r.h * 0.5, r.w * 0.24
    lg.setColor(color)
    lg.setLineWidth(math.max(1.5, r.w * 0.11))
    if icon == 'plus' or icon == 'minus' then
        lg.line(cx - k, cy, cx + k, cy)
        if icon == 'plus' then lg.line(cx, cy - k, cx, cy + k) end
    elseif icon == 'fold' then
        lg.line(cx - k, cy + k * 0.5, cx, cy - k * 0.5, cx + k, cy + k * 0.5)
    else
        lg.line(cx - k, cy - k * 0.5, cx, cy + k * 0.5, cx + k, cy - k * 0.5)
    end
end

local function draw_btn(lg, fonts, rect, bg, border, color)
    lg.setColor(bg)
    lg.rectangle('fill', rect.x, rect.y, rect.w, rect.h, rect.h * 0.24)
    lg.setColor(border)
    lg.setLineWidth(1)
    lg.rectangle('line', rect.x, rect.y, rect.w, rect.h, rect.h * 0.24)
    if rect.icon then return draw_icon(lg, rect, rect.icon, color) end
    local gap = rect.h * 0.18
    local wide = fonts.sm:getWidth(rect.label) + gap + fonts.xs:getWidth(rect.key)
    local x = rect.x + (rect.w - wide) * 0.5
    lg.setColor(color)
    lg.setFont(fonts.sm)
    lg.print(rect.label, x, rect.y + (rect.h - fonts.sm:getHeight()) * 0.5)
    tint(lg, color, 0.62)
    lg.setFont(fonts.xs)
    lg.print(rect.key, x + fonts.sm:getWidth(rect.label) + gap, rect.y + (rect.h - fonts.xs:getHeight()) * 0.5)
end

local function draw_lamp(lg, x, y, r, st, pulse)
    local bad = st.status_kind == 'error' or st.status_kind == 'offline'
    local color = st.autoplay and COLORS.amber or (bad and COLORS.stop or (st.suggestion and COLORS.play or COLORS.muted))
    if st.autoplay then
        tint(lg, color, 0.25 + 0.25 * pulse)
        lg.circle('fill', x, y, r * 1.9)
    end
    lg.setColor(color)
    lg.circle('fill', x, y, r)
end

function RA.hud.draw(lg)
    if not RA.cfg.state.visible or not G or not G.SETTINGS or G.SETTINGS.paused or G.OVERLAY_MENU then
        return
    end
    lg.origin()
    lg.setShader()
    local w, h = lg.getDimensions()
    local lay = RA.hud.layout(w, h)
    local px, pad = lay.px, lay.pad
    local fonts = load_fonts(lg, px)
    local st = RA.app.state
    local adv = st.suggestion
    local accent = action_color(adv, st.status_kind)
    local pulse = 0.5 + 0.5 * math.sin(RA.hud.anim_t * (st.autoplay and 6.0 or 2.6))

    if adv then draw_highlights(lg, fonts, adv, px) end

    -- Panel shell
    local rad = px * 0.55
    lg.setColor(COLORS.bg)
    lg.rectangle('fill', lay.x, lay.y, lay.pw, lay.ph, rad)
    lg.setColor(st.autoplay and COLORS.amber or (st.status_kind == 'error' and COLORS.stop or COLORS.border))
    lg.setLineWidth(st.autoplay and 2.5 or 1.2)
    lg.rectangle('line', lay.x, lay.y, lay.pw, lay.ph, rad)

    -- Between two decisions the last estimate stays, dimmed and marked as old. Advice never stays.
    local wr, curve, old = RA.hud.wr_display, st.curve, false
    if not wr and not adv and (st.phase or st.trans_reason) and st.status_kind ~= 'offline' and st.status_kind ~= 'error' then
        wr, curve = RA.hud.wr_last_settled, st.last_curve
        old = wr ~= nil
    end
    local wr_color = (wr and not old) and COLORS.text or COLORS.muted
    local wr_str = format_win_rate_hero(wr)
    local lamp_x, lamp_r = lay.x + pad + px * 0.3, px * 0.26
    draw_lamp(lg, lamp_x, lay.y + lay.header_h * 0.5, lamp_r, st, pulse)

    if lay.collapsed then
        lg.setFont(fonts.main)
        lg.setColor(wr_color)
        lg.print(wr_str, lamp_x + px * 0.8, lay.y + (lay.ph - fonts.main:getHeight()) * 0.5)
        lg.setFont(fonts.xs)
        lg.setColor(st.autoplay and COLORS.amber or COLORS.muted)
        lg.print(st.autoplay and '托管中' or '通关率', lamp_x + px * 3.9, lay.y + (lay.ph - fonts.xs:getHeight()) * 0.5)
        draw_btn(lg, fonts, lay.btns.collapse, COLORS.btn, COLORS.border, COLORS.text)
        return
    end

    -- Title
    lg.setFont(fonts.sm)
    lg.setColor(st.autoplay and COLORS.amber or COLORS.text)
    local title = st.autoplay and '托管中 · Esc 停止' or ('通往底注 8 · ' .. (PHASE_LABEL[st.phase] or '待机'))
    lg.print(utf8_fit(fonts.sm, title, lay.btns.scale_dn.x - lamp_x - px * 0.9), lamp_x + px * 0.7,
        lay.y + (lay.header_h - fonts.sm:getHeight()) * 0.5)
    for _, id in ipairs({ 'scale_dn', 'scale_up', 'collapse' }) do
        draw_btn(lg, fonts, lay.btns[id], COLORS.btn, COLORS.border, COLORS.text)
    end

    -- Road
    local ix, iw = lay.x + pad, lay.pw - pad * 2
    local cy = lay.y + lay.header_h
    local scene_h = px * 5.4
    draw_scene(lg, fonts, ix, cy, iw, scene_h, px, st.autoplay, curve)
    cy = cy + scene_h + px * 0.35

    -- Left: the win rate. Its last line rests on the same base as the advice on the right.
    local block_h = px * 3.85
    lg.setFont(fonts.xs)
    lg.setColor((wr and st.basis == 'outside') and COLORS.discard or COLORS.muted)
    local basis = old and '预估通关率 · 更新中' or (wr and (BASIS_LABEL[st.basis] or BASIS_LABEL.raw)) or '预估通关率 · 暂无'
    local left_w = math.max(px * 9.3, fonts.xs:getWidth(basis) + px * 0.3)
    lg.print(basis, ix, cy + block_h - fonts.xs:getHeight())
    lg.setFont(fonts.big)
    lg.setColor(wr_color)
    local big_y = cy + (block_h - fonts.xs:getHeight() - fonts.big:getHeight()) * 0.5
    lg.print(wr_str, ix, big_y)
    if RA.hud.delta_val ~= nil and RA.hud.delta_timer > 0 then
        local d = RA.hud.delta_val
        local col, alpha = (d >= 0) and COLORS.play or COLORS.stop, math.min(1.0, RA.hud.delta_timer / 0.6)
        local dx, dy, k = ix + fonts.big:getWidth(wr_str) + px * 0.35, big_y + fonts.big:getHeight() * 0.5, px * 0.3
        local up = (d >= 0) and -1 or 1
        tint(lg, col, alpha)
        lg.polygon('fill', dx, dy - up * k * 0.7, dx + k * 2, dy - up * k * 0.7, dx + k, dy + up * k)
        lg.setFont(fonts.xs)
        lg.print(string.format('%.1f', math.abs(d)), dx + k * 2 + px * 0.2, dy - fonts.xs:getHeight() * 0.5)
    end

    -- Right: what to do now.
    local rx = ix + left_w + px * 0.7
    local rw = ix + iw - rx
    lg.setColor(COLORS.border)
    lg.setLineWidth(1)
    lg.line(rx - px * 0.45, cy + px * 0.15, rx - px * 0.45, cy + block_h - px * 0.1)
    local badge, main, sub = '待机', '等待建议', ''
    if adv then
        badge, main, sub = format_advice(adv)
    elseif st.status_kind == 'offline' then
        badge, main = '断线', '等待重新连接'
    elseif st.status_kind == 'error' or st.trans_reason or (not st.phase and st.status
        and st.status ~= '' and st.status ~= RA.STOP_REASONS.menu and st.status ~= RA.STOP_REASONS.no_game) then
        badge, main = st.trans_reason and '等待' or '暂停', st.status
    elseif not st.phase then
        main = '进入对局后开始'
    end
    lg.setFont(fonts.xs)
    local bw, bh = fonts.xs:getWidth(badge) + px * 0.8, math.max(px * 1.1, fonts.xs:getHeight())
    lg.setColor(accent)
    lg.rectangle('fill', rx, cy, bw, bh, bh * 0.32)
    lg.setColor(COLORS.ink)
    lg.print(badge, rx + px * 0.4, cy + (bh - fonts.xs:getHeight()) * 0.5)
    lg.setFont(fonts.main)
    lg.setColor(COLORS.text)
    lg.print(utf8_fit(fonts.main, main, rw), rx, cy + bh + (block_h - bh - fonts.xs:getHeight() - fonts.main:getHeight()) * 0.5)
    lg.setFont(fonts.xs)
    lg.setColor(COLORS.muted)
    lg.print(utf8_fit(fonts.xs, sub, rw), rx, cy + block_h - fonts.xs:getHeight())

    -- One status line, always in the same place.
    local bad = st.status_kind == 'error' or st.status_kind == 'offline'
    lg.setColor(bad and COLORS.stop or (st.autoplay and COLORS.amber or COLORS.muted))
    local line_y = cy + block_h
    lg.print(utf8_fit(fonts.xs, st.status or '', lay.btns.model.x - ix - px * 0.4), ix, line_y + (lay.btns.step.y - line_y - fonts.xs:getHeight()) * 0.5)

    draw_btn(lg, fonts, lay.btns.model, COLORS.btn_dis, COLORS.border, COLORS.muted)

    local can_step = adv ~= nil and not adv.unsupported and not RA.exec.is_busy()
    draw_btn(lg, fonts, lay.btns.step, can_step and COLORS.btn or COLORS.btn_dis, can_step and accent or COLORS.border,
        can_step and COLORS.text or COLORS.muted)
    draw_btn(lg, fonts, lay.btns.auto, st.autoplay and COLORS.btn_auto or COLORS.btn, st.autoplay and COLORS.amber or COLORS.border,
        st.autoplay and COLORS.amber or COLORS.text)
    local can_stop = st.autoplay or RA.exec.pending ~= nil
    draw_btn(lg, fonts, lay.btns.stop, can_stop and COLORS.btn_stop or COLORS.btn_dis, can_stop and COLORS.stop or COLORS.border,
        can_stop and COLORS.text or COLORS.muted)
end

-- ---- Application controller ----
RA.app = {
    state = {
        prev_written = nil,
        pending_ref = nil,
        phase = nil,
        delay = 0,
        tick = 0,
        write_age = 0,
        wait_age = 0,
        trans_age = 0,
        reason_age = 0,
        trans_reason = nil,
        basis = nil,
        suggestion = nil,
        win_rate = nil,
        curve = nil,
        status = '就绪',
        status_kind = 'idle',
        autoplay = false, -- ALWAYS OFF by default; never persisted
        last_game_ref = nil,
        last_run_ante = nil,
        last_run_round = nil,
    },
}

local function set_status(text, kind)
    RA.app.state.status = text
    RA.app.state.status_kind = kind or 'idle'
end

local function invalidate_file()
    local st = RA.app.state
    if st.prev_written and st.prev_written ~= '' then
        if love and love.filesystem and love.filesystem.write then
            pcall(love.filesystem.write, 'road-advisor.json', '\n')
        end
    end
    st.prev_written = nil
end

local function clear_advice()
    local st = RA.app.state
    st.suggestion = nil
    st.win_rate = nil
    st.curve = nil
    on_new_win_rate(nil)
end

local function stop_autoplay(reason)
    local st = RA.app.state
    local was_on = st.autoplay
    st.autoplay = false
    RA.exec.clear_pending()
    if was_on then
        set_status('已停：' .. (reason or '手动停止'), 'error')
    elseif reason then
        set_status(reason, 'error')
    end
end

-- Advice of the other model is void at once, and autoplay never goes on with another model by itself.
local function use_model(name)
    local st = RA.app.state
    if name == RA.model.choice then return end
    RA.model.choice = name
    local was_on = st.autoplay
    st.autoplay = false
    RA.exec.clear_pending()
    clear_advice()
    st.wait_age = 0
    set_status((was_on and '已停：已换成' or '已换成') .. RA.model.LABEL[name], 'idle')
end

local function switch_model()
    local name = (RA.model.choice == 'single') and 'average' or 'single'
    if not RA.model.write(name) then
        stop_autoplay('无法保存权重选择')
        return
    end
    use_model(name)
end

local function reset_for_new_run(announce)
    local st = RA.app.state
    local was_on = st.autoplay
    st.autoplay = false
    clear_advice()
    RA.exec.clear_pending()
    RA.exec.reset_lock()
    reset_win_rate_anim()
    if was_on or announce then
        set_status('已停：新开局或读档', 'idle')
    end
end

local function detect_run_change()
    local st = RA.app.state
    local g = G and G.GAME or nil
    if not g then return end
    local ante = g.round_resets and g.round_resets.ante or nil
    local round = g.round or nil
    -- A lower ante alone is no new run: Hieroglyph and Petroglyph take one off.
    if (st.last_game_ref ~= nil and g ~= st.last_game_ref)
        or (st.last_run_round ~= nil and round ~= nil and round < st.last_run_round) then
        reset_for_new_run(st.autoplay)
    end
    st.last_game_ref = g
    st.last_run_ante = ante
    st.last_run_round = round
end

local function stop_button_action()
    local st = RA.app.state
    local acted = false
    if RA.hud.drag then RA.hud.drag = nil; acted = true end
    if RA.exec.pending then RA.exec.clear_pending(); acted = true end
    if st.autoplay then st.autoplay = false; acted = true end
    if acted then set_status('已停：手动停止', 'idle') end
    return acted
end

local function trigger_single_step()
    local st = RA.app.state
    if not G or not G.SETTINGS or G.SETTINGS.paused or G.OVERLAY_MENU then
        set_status('已停：暂停菜单', 'error')
        return false
    end
    if not st.suggestion then
        set_status('无有效建议', 'idle')
        return false
    end
    if st.suggestion.unsupported then
        stop_autoplay('不支持此局面')
        return false
    end
    local ok, err = RA.exec.begin(st.suggestion, 'single')
    if ok then
        set_status('单步执行中…', 'active')
    else
        set_status(err or '执行失败', 'error')
    end
    return ok
end

local function toggle_autoplay()
    local st = RA.app.state
    if st.autoplay then
        stop_autoplay('手动停止')
        return false
    end
    if not G or not G.SETTINGS or G.SETTINGS.paused or G.OVERLAY_MENU then
        set_status('已停：暂停菜单', 'error')
        return false
    end
    if not st.phase then
        set_status('已停：不支持的场景', 'error')
        return false
    end
    st.autoplay = true
    RA.exec.cooldown = 0.25
    set_status('托管中 · Esc 停止', 'active')
    return true
end

local function build_ctx(phase)
    local ctx = {
        hand_count = (G and G.hand and G.hand.cards) and #G.hand.cards or 0,
        joker_count = (G and G.jokers and G.jokers.cards) and #G.jokers.cards or 0,
        discards_left = (G and G.GAME and G.GAME.current_round and G.GAME.current_round.discards_left) or 0,
        shop_card_count = (G and G.shop_jokers and G.shop_jokers.cards) and #G.shop_jokers.cards or 0,
        shop_voucher_count = (G and G.shop_vouchers and G.shop_vouchers.cards) and #G.shop_vouchers.cards or 0,
        shop_booster_count = (G and G.shop_booster and G.shop_booster.cards) and #G.shop_booster.cards or 0,
        consumable_count = (G and G.consumeables and G.consumeables.cards) and #G.consumeables.cards or 0,
        pack_count = (G and G.pack_cards and G.pack_cards.cards) and #G.pack_cards.cards or 0,
        blind_on_deck = G and G.GAME and G.GAME.blind_on_deck or nil,
        can_skip_blind = false,
    }
    if phase == 'blind_select' and (ctx.blind_on_deck == 'Small' or ctx.blind_on_deck == 'Big') then
        ctx.can_skip_blind = RA.ui.find_skip_blind_button(ctx.blind_on_deck) ~= nil
    end
    return ctx
end

function RA.app.poll(dt)
    local st = RA.app.state
    tick_hud_anim(dt)
    detect_run_change()

    if RA.exec.cooldown > 0 then
        RA.exec.cooldown = math.max(0, RA.exec.cooldown - dt)
    end

    -- Frame-rate execution pump
    local exec_res, exec_info = RA.exec.tick(dt)
    if exec_res == 'committed' then
        set_status('已执行，等待新局面…', 'active')
    elseif exec_res == 'sorted' then
        set_status(st.autoplay and '已排好顺序，重新确认…' or '已排好顺序，确认后再按 F9', 'active')
    elseif exec_res == 'failed' then
        if st.autoplay then
            stop_autoplay(exec_info or '执行失败')
        else
            set_status(exec_info or '执行失败', 'error')
        end
    end

    st.tick = st.tick + dt
    st.write_age = st.write_age + dt
    if st.tick < 0.12 then return end
    local elapsed = st.tick
    st.tick = 0
    use_model(RA.model.read())

    local snap, phase_or_reason = RA.public.snapshot()
    local phase = snap and phase_or_reason or nil
    local reason = (not snap) and phase_or_reason or nil

    -- Execution lock: unlock ONLY on a different new snapshot; 8s timeout stops autoplay (no retry)
    if RA.exec.lock_ref then
        if snap and snap ~= RA.exec.lock_ref then
            RA.exec.reset_lock()
        elseif snap == RA.exec.lock_ref then
            RA.exec.lock_elapsed = RA.exec.lock_elapsed + elapsed
            if RA.exec.lock_elapsed > RA.exec.LOCK_TIMEOUT then
                -- Keep lock_ref so we NEVER retry on the same snapshot
                if st.autoplay then
                    stop_autoplay('操作 8 秒未生效')
                else
                    set_status('已停：操作 8 秒未生效', 'error')
                end
                return
            end
        end
    end

    -- Scene / snapshot change invalidates previous suggestion immediately
    if snap ~= st.pending_ref or phase ~= st.phase then
        st.pending_ref = snap
        st.phase = phase
        st.delay = 0
        st.wait_age = 0
        clear_advice()
        RA.exec.clear_pending()
        invalidate_file()
    end

    if not snap then
        if RA.TRANSIENT_REASONS[reason] then
            if reason ~= st.trans_reason then st.trans_reason, st.reason_age = reason, 0 end
            st.trans_age = st.trans_age + elapsed
            st.reason_age = st.reason_age + elapsed
            local late = st.reason_age > (RA.GRACE[reason] or 25.0)
            if late and RA.STOP_REASONS[reason] then
                if st.autoplay then stop_autoplay(RA.STOP_REASONS[reason]) else set_status(RA.STOP_REASONS[reason], 'idle') end
            elseif st.autoplay then
                if st.trans_age > 25.0 then
                    stop_autoplay('过场超时')
                else
                    set_status('托管中 · 等待过场', 'active')
                end
            else
                set_status('等待画面就绪…', 'idle')
            end
        else
            st.trans_age, st.reason_age, st.trans_reason = 0, 0, nil
            if reason == 'game_over' or reason == 'menu' then
                reset_for_new_run(false)
            elseif reason == 'challenge' or reason == 'ante_over_8' then
                RA.exec.reset_lock()
            end
            local label = RA.STOP_REASONS[reason] or '不支持的场景'
            if st.autoplay then
                stop_autoplay(label)
            else
                set_status(label, 'idle')
            end
        end
        return
    end

    st.trans_age, st.reason_age, st.trans_reason = 0, 0, nil
    st.delay = st.delay + elapsed
    -- Pack cards and the hand under them are dealt one by one, without a state change at the end.
    if st.delay < ((phase == 'pack_opening') and 0.9 or 0.2) then
        set_status(st.autoplay and '托管中 · 稳定画面' or '稳定画面中…', 'idle')
        return
    end

    -- Heartbeat snapshot write
    if snap ~= st.prev_written or st.write_age > 1.5 then
        local ok, wrote = pcall(love.filesystem.write, 'road-advisor.json', snap .. '\n')
        if ok and wrote ~= false then
            st.prev_written = snap
            st.write_age = 0
        end
    end

    -- Read & strictly validate response (>5s stale => disconnected)
    st.wait_age = st.wait_age + elapsed
    local iok, info = pcall(love.filesystem.getInfo, 'road-advice.txt')
    local now = os.time()
    if not iok or not info or (info.size and info.size > 100000) or (info.modtime and (now - info.modtime > 5)) then
        clear_advice()
        if st.wait_age > 5.0 then
            if st.autoplay then
                stop_autoplay('断线')
            else
                set_status('已停：断线', 'offline')
            end
        else
            set_status('等待推理…', 'idle')
        end
        return
    end

    local rok, raw = pcall(love.filesystem.read, 'road-advice.txt')
    if not rok or type(raw) ~= 'string' then
        clear_advice()
        set_status('等待推理…', 'idle')
        return
    end

    local adv, perr = RA.proto.parse_advice(raw, snap, phase, build_ctx(phase))
    if adv and adv.extras.model and adv.extras.model ~= RA.model.choice then adv, perr = nil, 'stale_ref' end
    if not adv then
        clear_advice()
        if perr == 'stale_ref' then
            if st.wait_age > 5.0 then
                if st.autoplay then
                    stop_autoplay('断线')
                else
                    set_status('已停：断线', 'offline')
                end
            else
                set_status('推理中…', 'idle')
            end
        else
            local err_txt = ERROR_LABEL[perr] or '解析失败'
            if st.autoplay then
                stop_autoplay(err_txt)
            else
                set_status('已停：' .. err_txt, 'error')
            end
        end
        return
    end

    -- Valid exact-match advice
    st.wait_age = 0
    st.win_rate = adv.win_rate
    st.curve = adv.curve
    st.last_curve = adv.curve
    st.basis = adv.extras.basis
    on_new_win_rate(adv.win_rate)

    if adv.unsupported then
        st.suggestion = adv
        if st.autoplay then
            stop_autoplay('不支持此局面')
        else
            set_status('已停：不支持此局面', 'error')
        end
        return
    end

    st.suggestion = adv
    if st.autoplay then
        if not RA.exec.is_busy() and RA.exec.cooldown <= 0 then
            local ok, err = RA.exec.begin(adv, 'auto')
            if ok then
                set_status('托管中 · Esc 停止', 'active')
            else
                stop_autoplay(err or '执行失败')
            end
        elseif RA.exec.lock_ref then
            if RA.exec.lock_elapsed > RA.exec.LOCK_TIMEOUT then
                stop_autoplay('操作 8 秒未生效')
            else
                set_status('托管中 · Esc 停止', 'active')
            end
        else
            set_status('托管中 · Esc 停止', 'active')
        end
    else
        if RA.exec.is_locked_ref(adv.ref) then
            set_status('此快照已执行，等待新局面', 'idle')
        else
            set_status('F8 显隐 · F9 单步', 'idle')
        end
    end
end

-- ---- Mouse interaction (intercept ONLY inside HUD rect; pass-through everywhere else) ----
local function can_interact_hud()
    return RA.cfg.state.visible and G and G.SETTINGS and not G.SETTINGS.paused and not G.OVERLAY_MENU
end

local function handle_hud_button(id)
    if id == 'collapse' then
        RA.cfg.state.collapsed = not RA.cfg.state.collapsed
        RA.cfg.save()
        return true
    elseif id == 'scale_dn' then
        RA.cfg.state.scale = RA.cfg.clamp_scale(RA.cfg.state.scale - 0.1)
        RA.cfg.save()
        return true
    elseif id == 'scale_up' then
        RA.cfg.state.scale = RA.cfg.clamp_scale(RA.cfg.state.scale + 0.1)
        RA.cfg.save()
        return true
    elseif id == 'step' then
        trigger_single_step()
        return true
    elseif id == 'auto' then
        toggle_autoplay()
        return true
    elseif id == 'stop' then
        stop_button_action()
        return true
    elseif id == 'model' then
        switch_model()
        return true
    end
    return false
end

function RA.app.mousepressed(x, y, button)
    if button ~= 1 or not can_interact_hud() then return false end
    local w, h = love.graphics.getDimensions()
    local lay = RA.hud.layout(w, h)
    if not point_in(lay.panel, x, y) then return false end
    for id, rect in pairs(lay.btns) do
        if point_in(rect, x, y) then
            if id == 'collapse' and lay.collapsed then
                RA.hud.drag = { ox = x - lay.x, oy = y - lay.y, sx = x, sy = y, moved = false, click_btn = 'collapse' }
                return true
            end
            handle_hud_button(id)
            return true
        end
    end
    if point_in(lay.header, x, y) or lay.collapsed then
        RA.hud.drag = { ox = x - lay.x, oy = y - lay.y, sx = x, sy = y, moved = false }
    end
    return true
end

function RA.app.mousemoved(x, y)
    local d = RA.hud.drag
    if not d then return false end
    if math.abs(x - d.sx) > 4 or math.abs(y - d.sy) > 4 then
        d.moved = true
    end
    if d.moved then
        local w, h = love.graphics.getDimensions()
        local lay = RA.hud.layout(w, h)
        RA.cfg.state.x = clamp(math.floor(x - d.ox), lay.margin, w - lay.pw - lay.margin)
        RA.cfg.state.y = clamp(math.floor(y - d.oy), lay.margin, h - lay.ph - lay.margin)
    end
    return true
end

function RA.app.mousereleased(x, y, button)
    local d = RA.hud.drag
    if not d or button ~= 1 then return false end
    RA.hud.drag = nil
    if d.moved then
        RA.cfg.save()
    elseif d.click_btn then
        handle_hud_button(d.click_btn)
    end
    return true
end

function RA.app.keypressed(k)
    if k == 'f7' then
        if not can_interact_hud() then return false end
        switch_model()
        return true
    elseif k == 'f8' then
        RA.cfg.state.visible = not RA.cfg.state.visible
        RA.cfg.save()
        return true
    elseif k == 'f9' then
        trigger_single_step()
        return true
    elseif k == 'f10' then
        toggle_autoplay()
        return true
    elseif k == 'escape' then
        -- OPUS-BRIEF §2: Esc intercepts ONCE only when autoplay is ON; otherwise pass to game
        if RA.app.state.autoplay then
            RA.app.state.autoplay = false
            RA.exec.clear_pending()
            set_status('已停：手动停止', 'idle')
            return true
        end
        return false
    end
    return false
end

-- ---- Hook into LÖVE callbacks (all pcall-guarded so Lua errors never crash game) ----
pcall(RA.cfg.load)
RA.model.choice = RA.model.read()
RA.app.state.autoplay = false

local orig_update = love.update
function love.update(dt)
    if orig_update then orig_update(dt) end
    local ok = pcall(RA.app.poll, dt)
    if not ok then
        RA.app.state.autoplay = false
        RA.exec.clear_pending()
        clear_advice()
        set_status('已停：内部异常', 'error')
    end
end

local orig_keypressed = love.keypressed
function love.keypressed(k, ...)
    local ok, handled = pcall(RA.app.keypressed, k)
    if not ok then
        RA.app.state.autoplay = false
        RA.exec.clear_pending()
        set_status('已停：内部异常', 'error')
    elseif handled then
        return
    end
    if orig_keypressed then return orig_keypressed(k, ...) end
end

local orig_mousepressed = love.mousepressed
function love.mousepressed(x, y, button, ...)
    local ok, handled = pcall(RA.app.mousepressed, x, y, button)
    if ok and handled then return end
    if orig_mousepressed then return orig_mousepressed(x, y, button, ...) end
end

local orig_mousemoved = love.mousemoved
function love.mousemoved(x, y, dx, dy, ...)
    local ok, handled = pcall(RA.app.mousemoved, x, y)
    if ok and handled then return end
    if orig_mousemoved then return orig_mousemoved(x, y, dx, dy, ...) end
end

local orig_mousereleased = love.mousereleased
function love.mousereleased(x, y, button, ...)
    local ok, handled = pcall(RA.app.mousereleased, x, y, button)
    if ok and handled then return end
    if orig_mousereleased then return orig_mousereleased(x, y, button, ...) end
end

local orig_draw = love.draw
function love.draw()
    if orig_draw then orig_draw() end
    if not RA.cfg.state.visible or not G or not G.SETTINGS or G.SETTINGS.paused or G.OVERLAY_MENU then
        return
    end
    local lg = love.graphics
    lg.push('all')
    local ok = pcall(RA.hud.draw, lg)
    lg.pop()
    if not ok then
        RA.app.state.autoplay = false
        RA.exec.clear_pending()
        set_status('已停：绘制异常', 'error')
    end
end

-- Expose for headless LuaJIT unit tests only when explicitly requested
if _G.__ROAD_ADVISOR_TEST_HOOK then
    _G.__ROAD_ADVISOR_TEST_HOOK(RA)
end

print('[RoadAdvisor] 0.4.2 Night Road HUD loaded (autoplay OFF)')
end
