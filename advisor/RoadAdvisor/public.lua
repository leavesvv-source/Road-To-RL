-- Road to RL Advisor 0.4.2 · Public state exporter & advice protocol parser.
-- Strictly read-only public player info. Never reads seed, RNG, draw order, or face-down cards.
do
local RA = {
    VERSION = '0.3.0',
    NULL = {},
    ARRAY_MT = {},
    ALLOWED_ACTIONS = {
        PlayHand = true,
        Discard = true,
        BuyCard = true,
        BuyVoucher = true,
        OpenBooster = true,
        RerollShop = true,
        NextRound = true,
        SelectBlind = true,
        SkipBlind = true,
        CashOut = true,
        UseConsumable = true,
        SellJoker = true,
        SellConsumable = true,
        BuyAndUse = true,
        PickPackCard = true,
        SkipPack = true,
        RerollBoss = true,
        Skip = true,
    },
    SAFE_VALIDATORS = {
        can_play = true,
        can_discard = true,
        can_buy = true,
        can_redeem = true,
        can_open = true,
        can_reroll = true,
        can_use_consumeable = true,
        can_select_card = true,
        can_sell_card = true,
        can_buy_and_use = true,
        can_skip_booster = true,
        reroll_boss_button = true,
    },
    -- Seconds a reason may last before autoplay stops. Cards are briefly turned while they are dealt.
    GRACE = { play_tarot = 25.0 },
    STOP_REASONS = {
        paused = '暂停菜单',
        overlay = '菜单已打开',
        dragging = '正在拖拽卡牌',
        challenge = '暂不支持挑战局',
        ante_over_8 = '底注大于 8',
        won = '已通关，无尽模式不提供建议',
        game_over = '对局已结束',
        menu = '已返回菜单',
        play_tarot = '消耗牌结算超时',
        unsupported_state = '不支持的场景',
        no_game = '未进入对局',
        error = '读取局面异常',
    },
    TRANSIENT_REASONS = {
        locked = true,
        not_complete = true,
        play_busy = true,
        no_hand = true,
        no_buttons = true,
        shop_loading = true,
        blind_loading = true,
        round_eval_loading = true,
        pack_loading = true,
        play_tarot = true,
        transition = true,
    },
}

-- ---- JSON encoder (single-line RFC-8259, sorted object keys) ----
local json_escape_map = {
    ['"'] = '\\"',
    ['\\'] = '\\\\',
    ['\b'] = '\\b',
    ['\f'] = '\\f',
    ['\n'] = '\\n',
    ['\r'] = '\\r',
    ['\t'] = '\\t',
}

local function escape_str(s)
    return (s:gsub('[%c"\\]', function(ch)
        return json_escape_map[ch] or string.format('\\u%04x', ch:byte())
    end))
end

local function json_encode(v)
    if v == nil or v == RA.NULL then return 'null' end
    local kind = type(v)
    if kind == 'string' then
        return '"' .. escape_str(v) .. '"'
    elseif kind == 'boolean' then
        return v and 'true' or 'false'
    elseif kind == 'number' then
        if v ~= v or v == math.huge or v == -math.huge then return 'null' end
        return tostring(v)
    elseif kind ~= 'table' then
        return 'null'
    end
    if getmetatable(v) == RA.ARRAY_MT then
        local out = {}
        for i = 1, #v do
            out[i] = json_encode(v[i])
        end
        return '[' .. table.concat(out, ',') .. ']'
    end
    local keys = {}
    for k in pairs(v) do
        if type(k) == 'string' then
            keys[#keys + 1] = k
        end
    end
    table.sort(keys)
    local out = {}
    for i = 1, #keys do
        local k = keys[i]
        out[i] = json_encode(k) .. ':' .. json_encode(v[k])
    end
    return '{' .. table.concat(out, ',') .. '}'
end

function RA.array(t)
    return setmetatable(t or {}, RA.ARRAY_MT)
end

RA.json = {
    encode = json_encode,
    escape_str = escape_str,
}

-- ---- UI tree lookup helpers (read-only) ----
local function find_matching(root, pred, visited)
    if not root or type(root) ~= 'table' then return nil end
    visited = visited or {}
    if visited[root] then return nil end
    visited[root] = true
    if pred(root) then return root end
    local children = root.children
    if type(children) == 'table' then
        for _, v in pairs(children) do
            local hit = find_matching(v, pred, visited)
            if hit then return hit end
            if type(v) == 'table' and type(v.config) == 'table' and type(v.config.object) == 'table' then
                local obj = v.config.object
                if obj.UIRoot then
                    hit = find_matching(obj.UIRoot, pred, visited)
                    if hit then return hit end
                end
            end
        end
    end
    return nil
end

local function get_uie_by_id(uibox, id)
    if not uibox then return nil end
    if type(uibox.get_UIE_by_ID) == 'function' then
        local ok, el = pcall(uibox.get_UIE_by_ID, uibox, id)
        if ok and el then return el end
    end
    return find_matching(uibox.UIRoot, function(node)
        return type(node.config) == 'table' and node.config.id == id
    end)
end

RA.ui = {
    find_matching = find_matching,
    get_uie_by_id = get_uie_by_id,
    find_button = function(root, button_name, func_name)
        return find_matching(root, function(node)
            local cfg = node.config
            if type(cfg) ~= 'table' then return false end
            if button_name and cfg.button == button_name then return true end
            if func_name and cfg.func == func_name then return true end
            return false
        end)
    end,
    find_play_button = function()
        return G and G.buttons and get_uie_by_id(G.buttons, 'play_button') or nil
    end,
    find_discard_button = function()
        return G and G.buttons and get_uie_by_id(G.buttons, 'discard_button') or nil
    end,
    find_next_round_button = function()
        return G and G.shop and get_uie_by_id(G.shop, 'next_round_button') or nil
    end,
    find_reroll_button = function()
        if not (G and G.shop and G.shop.UIRoot) then return nil end
        return find_matching(G.shop.UIRoot, function(node)
            local cfg = node.config
            return type(cfg) == 'table' and (cfg.func == 'can_reroll' or cfg.button == 'reroll_shop')
        end)
    end,
    find_blind_box = function(which)
        if not (G and G.blind_select_opts and type(which) == 'string') then return nil end
        return G.blind_select_opts[which:lower()]
    end,
    find_select_blind_button = function(which)
        local box = RA.ui.find_blind_box(which)
        if not box then return nil end
        return get_uie_by_id(box, 'select_blind_button')
    end,
    find_skip_blind_button = function(which)
        if which ~= 'Small' and which ~= 'Big' then return nil end
        local box = RA.ui.find_blind_box(which)
        if not (box and box.UIRoot) then return nil end
        return find_matching(box.UIRoot, function(node)
            local cfg = node.config
            return type(cfg) == 'table' and cfg.button == 'skip_blind'
        end)
    end,
    find_skip_pack_button = function()
        local box = G and G.booster_pack
        if not (box and box.UIRoot) then return nil end
        return find_matching(box.UIRoot, function(node)
            local cfg = node.config
            return type(cfg) == 'table' and (cfg.func == 'can_skip_booster' or cfg.button == 'skip_booster')
        end)
    end,
    find_reroll_boss_button = function()
        if not G then return nil end
        for _, box in ipairs({ G.blind_prompt_box or false, G.blind_select or false }) do
            if type(box) == 'table' and box.UIRoot then
                local el = find_matching(box.UIRoot, function(node)
                    local cfg = node.config
                    return type(cfg) == 'table' and (cfg.func == 'reroll_boss_button' or cfg.button == 'reroll_boss')
                end)
                if el then return el end
            end
        end
        return nil
    end,
    -- The USE / SELECT / SELL button that the game attaches to a highlighted card.
    find_card_button = function(card, child, funcs)
        local box = card and card.children and card.children[child]
        if not (box and box.UIRoot) then return nil end
        return find_matching(box.UIRoot, function(node)
            local cfg = node.config
            return type(cfg) == 'table' and type(cfg.func) == 'string' and funcs[cfg.func] == true
        end)
    end,
    find_cash_out_button = function()
        if not G then return nil end
        if G.round_eval then
            local el = get_uie_by_id(G.round_eval, 'cash_out_button')
            if el and el.config and el.config.button == 'cash_out' then return el end
        end
        if G.I and type(G.I.UIBOX) == 'table' then
            for _, box in pairs(G.I.UIBOX) do
                if type(box) == 'table' then
                    local el = get_uie_by_id(box, 'cash_out_button')
                    if el and el.config and el.config.button == 'cash_out' then return el end
                end
            end
        end
        return nil
    end,
}

-- ---- Public card & state snapshot exporter ----
local function pick(t, names)
    local v = {}
    if type(t) ~= 'table' then return v end
    for k in names:gmatch('%S+') do
        local x = t[k]
        if type(x) == 'number' or type(x) == 'string' or type(x) == 'boolean' then
            v[k] = x
        end
    end
    return v
end

local function face(c)
    local a = c.ability or {}
    local key = c.config and c.config.center and c.config.center.key
    assert(type(key) == 'string' and key ~= '', 'missing center key')
    local f = {
        key = key,
        edition = (c.edition and c.edition.type) or nil,
        seal = c.seal or nil,
        perma_bonus = a.perma_bonus or 0,
    }
    if key == 'm_stone' then
        -- The rank is hidden. The deck view lists the card in the row of its suit.
        f.suit = c.base and c.base.suit or nil
    elseif c.config.card_key then
        f.front = c.config.card_key
    end
    return f
end

local ABILITY_FIELDS = 'bonus d_size extra_value h_dollars h_mult h_size h_x_mult hands_played_at_create mult p_dollars perma_bonus t_chips t_mult x_mult played_this_ante burnt_hand caino_xmult invis_rounds loyalty_remaining to_do_poker_hand yorick_discards'
local EXTRA_FIELDS = 'chips mult x_mult Xmult xmult odds dollars bonus chip_mod mult_mod every discard increase decrease current s_mult suit size faces hand_add discard_sub d_remaining max min poker_hand h_size h_plays h_mod discards'
local GAME_FIELDS = 'dollars chips skips blind_on_deck hands_played last_hand_played last_tarot_planet round bankrupt_at unused_discards interest_cap interest_amount discount_percent inflation rental_rate'
local ROUND_FIELDS = 'discards_left discards_used hands_left hands_played free_rerolls reroll_cost'
-- The card a joker names in its text. Exported only while that joker is on screen.
local TARGETS = {
    ancient_card = { joker = 'j_ancient', fields = 'suit' },
    castle_card = { joker = 'j_castle', fields = 'suit' },
    idol_card = { joker = 'j_idol', fields = 'rank suit' },
    mail_card = { joker = 'j_mail', fields = 'rank' },
}

-- Same predicate at observation and commit. A settled back is selectable.
local function stable_card(c)
    if not c or c.removed or c.REMOVED or c.getting_sliced or c.destroyed
        or (tonumber(c.dissolve) or 0) > 0.01 then return false end
    return (c.facing == 'front' and (not c.sprite_facing or c.sprite_facing == 'front'))
        or (c.facing == 'back' and c.sprite_facing == 'back')
end

local function zone(area, require_buy_button)
    local cards = {}
    if not (area and type(area.cards) == 'table') then
        return RA.array(cards), true
    end
    for i = 1, #area.cards do
        local c = area.cards[i]
        if not stable_card(c) then return nil, 'transition' end
        if c.facing == 'back' then
            if area ~= G.hand and area ~= G.jokers then return nil, 'transition' end
            local a = c.ability or {}
            -- Only public action restrictions. Never attach a front, price or card identity.
            cards[i] = {face_down = true, forced = not not a.forced_selection,
                sellable = area == G.jokers and not a.eternal}
        else
            if require_buy_button then
                if not (c.children and c.children.buy_button and c.children.buy_button.UIRoot) then
                    return nil, 'shop_loading'
                end
            end
            local f = face(c)
            local a = c.ability or {}
            f.debuff = not not c.debuff
            if type(c.cost) == 'number' then f.cost = c.cost end
            if type(c.sell_cost) == 'number' then f.sell_cost = c.sell_cost end
            f.ability = pick(a, ABILITY_FIELDS)
            if type(a.extra) == 'table' then
                f.ability.extra = pick(a.extra, EXTRA_FIELDS)
            elseif type(a.extra) == 'number' then
                f.ability.extra = a.extra
            end
            f.stickers = pick(a, 'eternal perishable perish_tally rental')
            f.stickers.pinned = not not c.pinned
            f.forced = not not a.forced_selection
            cards[i] = f
        end
    end
    return RA.array(cards), true
end

local function has_blocking_lock()
    local ctrl = G and G.CONTROLLER
    if not ctrl then return false end
    if ctrl.dragging and ctrl.dragging.target then return 'dragging' end
    if ctrl.lock_input or ctrl.locked then return 'locked' end
    local locks = ctrl.locks
    if type(locks) == 'table' then
        if locks.use or locks.selling_card or locks.toggle_shop or locks.skip_blind or locks.boss_reroll
            or locks.shop_reroll or locks.wipe or locks.load then
            return 'locked'
        end
    end
    if type(G.GAME) == 'table' and (tonumber(G.GAME.STOP_USE) or 0) > 0 then return 'locked' end
    return nil
end

local function classify_state()
    if not G or not G.STATES or not G.GAME then return nil, 'no_game' end
    if G.SETTINGS and G.SETTINGS.paused then return nil, 'paused' end
    if G.OVERLAY_MENU then return nil, 'overlay' end
    local block = has_blocking_lock()
    if block then return nil, block end
    local st, S = G.STATE, G.STATES
    if st == S.SELECTING_HAND then return 'selecting_hand' end
    if st == S.SHOP then return 'shop' end
    if st == S.BLIND_SELECT then return 'blind_select' end
    if st == S.ROUND_EVAL then return 'round_eval' end
    if st == S.HAND_PLAYED or st == S.DRAW_TO_HAND or st == S.NEW_ROUND then
        return nil, 'transition'
    end
    if st == S.GAME_OVER then return nil, 'game_over' end
    if st == S.MENU or st == S.SPLASH then return nil, 'menu' end
    if st ~= nil and (st == S.TAROT_PACK or st == S.PLANET_PACK or st == S.SPECTRAL_PACK
        or st == S.STANDARD_PACK or st == S.BUFFOON_PACK) then
        return 'pack_opening'
    end
    if st == S.PLAY_TAROT then return nil, 'play_tarot' end
    return nil, 'unsupported_state'
end

local function pack_kind()
    local st, S = G.STATE, G.STATES
    return (st == S.TAROT_PACK and 'Arcana') or (st == S.PLANET_PACK and 'Celestial')
        or (st == S.SPECTRAL_PACK and 'Spectral') or (st == S.STANDARD_PACK and 'Standard') or 'Buffoon'
end

local function encode_shop(r, require_buttons)
    local cards, e1 = zone(G.shop_jokers, require_buttons)
    if not cards then return nil, e1 end
    local boosters, e2 = zone(G.shop_booster, require_buttons)
    if not boosters then return nil, e2 end
    local vouchers, e3 = zone(G.shop_vouchers, require_buttons)
    if not vouchers then return nil, e3 end
    return {
        cards = cards, boosters = boosters, vouchers = vouchers,
        reroll_cost = (type(r.reroll_cost) == 'number') and r.reroll_cost or 0,
    }
end

-- The Eye and The Mouth remember which hands were played this round. So does anyone who watched.
local function encode_history(blind, out)
    local eye = {}
    if type(blind.hands) == 'table' then
        for name, used in pairs(blind.hands) do
            if used == true and type(name) == 'string' then eye[#eye + 1] = name end
        end
        table.sort(eye)
    end
    out.eye_hands = RA.array(eye)
    if type(blind.only_hand) == 'string' then out.mouth_hand = blind.only_hand end
    return out
end

local function encode_blind(g, b)
    if not (g.blind and g.blind.config and g.blind.config.blind) then return RA.NULL end
    local config = g.blind.config.blind
    local key = config.key or (b.blind_choices and g.blind_on_deck and b.blind_choices[g.blind_on_deck])
    if not key or key == '' then return RA.NULL end
    return encode_history(g.blind, {
        name = config.name or '',
        chips = g.blind.chips or 0,
        mult = config.mult or 1,
        dollars = g.blind.dollars or 0,
        key = key,
        disabled = not not g.blind.disabled,
        boss = not not g.blind.boss,
    })
end

local function snapshot_inner()
    local phase, reason = classify_state()
    if not phase then return nil, reason end
    if not G.STATE_COMPLETE then return nil, 'not_complete' end

    local g = G.GAME
    local r, b = g.current_round, g.round_resets
    if not r or not b or not g.selected_back or not g.selected_back.effect or not g.selected_back.effect.center then
        return nil, 'no_game'
    end
    if g.challenge then return nil, 'challenge' end
    if (b.ante or 1) > 8 then return nil, g.won and 'won' or 'ante_over_8' end

    -- Phase-specific readiness checks before reading cards
    local hand_cards
    local shop_data, pack_data
    if phase == 'selecting_hand' then
        if not G.play or not G.play.cards or #G.play.cards ~= 0 then return nil, 'play_busy' end
        if not G.hand or not G.hand.cards or #G.hand.cards < 1 then return nil, 'no_hand' end
        if not G.buttons then return nil, 'no_buttons' end
        local hc, err = zone(G.hand, false)
        if not hc then return nil, err end
        hand_cards = hc
    elseif phase == 'shop' then
        if not G.shop or not G.shop_jokers or not G.shop_vouchers or not G.shop_booster then
            return nil, 'shop_loading'
        end
        local data, err = encode_shop(r, true)
        if not data then return nil, err end
        shop_data = data
        hand_cards = RA.array({})
    elseif phase == 'blind_select' then
        if not G.blind_select or not G.blind_select_opts then return nil, 'blind_loading' end
        local which = g.blind_on_deck
        if which ~= 'Small' and which ~= 'Big' and which ~= 'Boss' then return nil, 'blind_loading' end
        if not RA.ui.find_select_blind_button(which) then return nil, 'blind_loading' end
        hand_cards = RA.array({})
    elseif phase == 'round_eval' then
        if not G.round_eval then return nil, 'round_eval_loading' end
        if not RA.ui.find_cash_out_button() then return nil, 'round_eval_loading' end
        hand_cards = RA.array({})
    elseif phase == 'pack_opening' then
        local left = g.pack_choices
        if not (G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0) or type(left) ~= 'number' or left < 1
            or not RA.ui.find_skip_pack_button() then
            return nil, 'pack_loading'
        end
        local pc, perr = zone(G.pack_cards, false)
        if not pc then return nil, perr end
        local hc, herr = zone(G.hand, false)
        if not hc then return nil, herr end
        hand_cards = hc
        pack_data = { kind = pack_kind(), choices_remaining = left, cards = pc }
        -- A pack bought in the shop leaves the shop's offers known. A tag's pack has no shop behind it.
        if G.shop and G.shop_jokers and G.shop_vouchers and G.shop_booster then
            local data, err = encode_shop(r, false)
            if not data then return nil, err end
            shop_data = data
        end
    end

    local jokers, jerr = zone(G.jokers, false)
    if not jokers then return nil, jerr end
    local consumables, cerr = zone(G.consumeables, false)
    if not consumables then return nil, cerr end

    local v = {
        version = 2,
        phase = phase,
        back = g.selected_back.effect.center.key,
        stake = g.stake,
        hand = hand_cards,
        jokers = jokers,
        consumables = consumables,
        hands = {},
        blinds = {},
        vouchers = RA.array({}),
        discard_size = (G.discard and G.discard.cards) and #G.discard.cards or 0,
    }

    v.game = pick(g, GAME_FIELDS)
    v.game.boss_rerolled = not not b.boss_rerolled
    v.game.ante = b.ante
    v.game.most_played_hand = r.most_played_poker_hand
    v.game.probabilities_normal = (g.probabilities and g.probabilities.normal) or 1
    v.game.joker_slots = (G.jokers and G.jokers.config and G.jokers.config.card_limit) or 0
    v.game.consumable_slots = (G.consumeables and G.consumeables.config and G.consumeables.config.card_limit) or 0
    v.game.hand_size = (G.hand and G.hand.config and G.hand.config.card_limit) or 0

    v.current_round = pick(r, ROUND_FIELDS)
    if phase == 'round_eval' and type(r.dollars) == 'number' then
        v.current_round.cash_out = r.dollars
    end
    local on_screen = {}
    for _, area in ipairs({ jokers, shop_data and shop_data.cards or {}, pack_data and pack_data.cards or {} }) do
        for i = 1, #area do if area[i].key then on_screen[area[i].key] = true end end
    end
    for name, target in pairs(TARGETS) do
        if on_screen[target.joker] and type(r[name]) == 'table' then
            v.current_round[name] = pick(r[name], target.fields)
        end
    end
    v.consumable_usage = pick(g.consumeable_usage_total, 'all tarot planet spectral tarot_planet')
    local tags = {}
    if type(g.tags) == 'table' then
        for i = 1, #g.tags do
            if type(g.tags[i].key) == 'string' then tags[#tags + 1] = g.tags[i].key end
        end
    end
    v.tags = RA.array(tags)

    if type(g.hands) == 'table' then
        for name, h in pairs(g.hands) do
            v.hands[name] = pick(h, 'chips mult played played_this_round level visible')
        end
    end

    local vouchers = {}
    if type(g.used_vouchers) == 'table' then
        for k, used in pairs(g.used_vouchers) do
            if used and type(k) == 'string' then vouchers[#vouchers + 1] = k end
        end
        table.sort(vouchers)
    end
    v.vouchers = RA.array(vouchers)

    local blind_ante = b.blind_ante or b.ante or 1
    local ante_scale = (g.starting_params and g.starting_params.ante_scaling) or 1
    for _, which in ipairs({'Small', 'Big', 'Boss'}) do
        local key = b.blind_choices and b.blind_choices[which]
        local t = key and G.P_BLINDS and G.P_BLINDS[key]
        if key and t then
            local base_amt = get_blind_amount and get_blind_amount(blind_ante) or 0
            v.blinds[which] = {
                key = key,
                state = b.blind_states and b.blind_states[which] or nil,
                tag = b.blind_tags and b.blind_tags[which] or nil,
                chips = math.floor(base_amt * (t.mult or 1) * ante_scale),
            }
            if v.blinds[which].tag == 'tag_orbital' then
                local by_ante = g.orbital_choices and g.orbital_choices[b.ante]
                v.blinds[which].orbital_hand = by_ante and by_ante[which] or nil
            end
        end
    end

    if phase == 'selecting_hand' or phase == 'round_eval' then
        v.blind = encode_blind(g, b)
    else
        v.blind = RA.NULL
    end

    if shop_data then v.shop = shop_data end
    if pack_data then v.pack = pack_data end

    -- Public deck composition only. Lexicographically sorted to erase draw order.
    local deck_out = {}
    if type(G.playing_cards) == 'table' then
        for i = 1, #G.playing_cards do
            local c = G.playing_cards[i]
            local f = face(c)
            -- Same rule as the game's own deck view. A card that left face down must not give itself away here.
            f.remaining = c.area == G.deck or (c.area == G.hand and c.facing == 'back') or not not (c.ability and c.ability.wheel_flipped)
            deck_out[#deck_out + 1] = json_encode(f)
        end
        table.sort(deck_out)
    end
    return '{"deck":[' .. table.concat(deck_out, ',') .. '],"state":' .. json_encode(v) .. '}', phase
end

local function snapshot()
    local ok, data, phase_or_reason = pcall(snapshot_inner)
    if not ok then return nil, 'error' end
    return data, phase_or_reason
end

RA.public = {
    stable_card = stable_card,
    pick = pick,
    face = face,
    zone = zone,
    classify_state = classify_state,
    snapshot = snapshot,
}

-- ---- Protocol parser for road-advice.txt ----
local function parse_index_list(s, allow_empty)
    if s == '' then
        return allow_empty and {} or nil
    end
    local out = {}
    local pos = 1
    while true do
        local comma = s:find(',', pos, true)
        local tok = comma and s:sub(pos, comma - 1) or s:sub(pos)
        if not tok:match('^%d+$') then return nil end
        local n = tonumber(tok)
        if not n or n ~= math.floor(n) then return nil end
        out[#out + 1] = n
        if not comma then break end
        pos = comma + 1
    end
    return out
end

local function parse_win_rate(s)
    if s == nil or s == 'NA' then return nil, true end
    if s:match('^%d+$') or s:match('^%d+%.%d+$') then
        local n = tonumber(s)
        if n and n == n and n >= 0.0 and n <= 1.0 then
            return n, true
        end
    end
    return nil, false
end

local function is_unique_range(list, max_n)
    local seen = {}
    for i = 1, #list do
        local v = list[i]
        if v < 1 or v > max_n or seen[v] then return false end
        seen[v] = true
    end
    return true
end

local function is_permutation(list, n)
    if #list ~= n then return false end
    return is_unique_range(list, n)
end

local function parse_curve(s)
    if type(s) ~= 'string' or s == '' then return nil end
    local out = {}
    local pos = 1
    while true do
        local comma = s:find(',', pos, true)
        local tok = comma and s:sub(pos, comma - 1) or s:sub(pos)
        local n, ok = parse_win_rate(tok)
        if not ok or n == nil then return nil end
        out[#out + 1] = n
        if #out > 8 then return nil end
        if not comma then break end
        pos = comma + 1
    end
    if #out ~= 8 then return nil end
    return out
end

local function parse_advice(raw, expected_ref, phase, ctx)
    if type(raw) ~= 'string' or raw == '' or #raw > 100000 then
        return nil, 'bad_file'
    end
    if raw:sub(-1) ~= '\n' then return nil, 'bad_format' end

    -- Split strictly on LF; preserve exact byte string on line 1
    local lines = {}
    local pos = 1
    local len = #raw
    while pos <= len do
        local nl = raw:find('\n', pos, true)
        if not nl then return nil, 'bad_format' end
        lines[#lines + 1] = raw:sub(pos, nl - 1)
        pos = nl + 1
    end
    if #lines < 2 then return nil, 'bad_format' end

    local ref = lines[1]
    local cmd = lines[2]
    local wr_str = lines[3] -- nil for legacy 2-line fallback
    local legacy = (#lines == 2)

    if ref ~= expected_ref then return nil, 'stale_ref' end
    if cmd:find('\r', 1, true) then return nil, 'bad_format' end

    local wr, wr_ok = parse_win_rate(wr_str)
    if not wr_ok then return nil, 'bad_win_rate' end

    -- Optional trailing key=value metadata lines after line 3 (unknown keys ignored)
    local curve, hand_order = nil, {}
    local extras = {}
    for i = 4, #lines do
        local ln = lines[i]
        if ln ~= '' then
            if ln:find('\r', 1, true) then return nil, 'bad_format' end
            local k, val = ln:match('^([%a_][%w_]*)=(.*)$')
            if not k then return nil, 'bad_format' end
            if k == 'curve' then
                curve = parse_curve(val)
            elseif k == 'hand' then
                hand_order = parse_index_list(val, true)
                if not hand_order then return nil, 'bad_indices' end
            else
                extras[k] = val
            end
        end
    end

    local action, ids_str, jokers_str = cmd:match('^([A-Za-z]+) ([%d,]+) ([%d,]*)$')
    if not action then return nil, 'bad_command' end
    if not RA.ALLOWED_ACTIONS[action] then return nil, 'bad_action' end

    local ids = parse_index_list(ids_str, false)
    local jokers = parse_index_list(jokers_str, true)
    if not ids or not jokers then return nil, 'bad_indices' end

    ctx = ctx or {}
    local res = {
        ref = ref,
        cmd = cmd,
        action = action,
        ids = ids,
        ids_str = ids_str,
        jokers = jokers,
        jokers_str = jokers_str,
        hand = hand_order,
        win_rate = wr,
        curve = curve,
        extras = extras,
        legacy = legacy,
        phase = phase,
    }

    if action == 'Skip' then
        if ids_str ~= '0' or #jokers > 0 then return nil, 'bad_indices' end
        res.unsupported = true
        return res
    end

    -- Orders to arrange first. Each must be a complete permutation of the cards on the table.
    if #jokers > 0 and not is_permutation(jokers, ctx.joker_count or 0) then return nil, 'bad_jokers' end
    if #hand_order > 0 and not is_permutation(hand_order, ctx.hand_count or 0) then return nil, 'bad_indices' end

    if action == 'PlayHand' or action == 'Discard' then
        if phase ~= 'selecting_hand' then return nil, 'wrong_phase' end
        if #ids < 1 or #ids > 5 then return nil, 'bad_indices' end
        if not is_unique_range(ids, ctx.hand_count or 0) then return nil, 'out_of_range' end
        if action == 'Discard' and (ctx.discards_left or 0) <= 0 then return nil, 'no_discards' end
        return res
    end

    if action == 'BuyCard' then
        if phase ~= 'shop' or #ids ~= 1 or not is_unique_range(ids, ctx.shop_card_count or 0) then
            return nil, 'bad_shop_slot'
        end
        return res
    elseif action == 'BuyVoucher' then
        if phase ~= 'shop' or #ids ~= 1 or not is_unique_range(ids, ctx.shop_voucher_count or 0) then
            return nil, 'bad_shop_slot'
        end
        return res
    elseif action == 'OpenBooster' then
        if phase ~= 'shop' or #ids ~= 1 or not is_unique_range(ids, ctx.shop_booster_count or 0) then
            return nil, 'bad_shop_slot'
        end
        return res
    elseif action == 'RerollShop' or action == 'NextRound' then
        if phase ~= 'shop' or ids_str ~= '0' then return nil, 'bad_indices' end
        return res
    elseif action == 'SelectBlind' then
        if phase ~= 'blind_select' or ids_str ~= '0' then return nil, 'bad_indices' end
        local w = ctx.blind_on_deck
        if w ~= 'Small' and w ~= 'Big' and w ~= 'Boss' then return nil, 'wrong_phase' end
        return res
    elseif action == 'SkipBlind' then
        if phase ~= 'blind_select' or ids_str ~= '0' then return nil, 'bad_indices' end
        if (ctx.blind_on_deck ~= 'Small' and ctx.blind_on_deck ~= 'Big') or not ctx.can_skip_blind then
            return nil, 'cannot_skip_blind'
        end
        return res
    elseif action == 'CashOut' then
        if phase ~= 'round_eval' or ids_str ~= '0' then return nil, 'bad_indices' end
        return res
    elseif action == 'SkipPack' then
        if phase ~= 'pack_opening' or ids_str ~= '0' then return nil, 'bad_indices' end
        return res
    elseif action == 'RerollBoss' then
        if phase ~= 'blind_select' or ids_str ~= '0' then return nil, 'bad_indices' end
        return res
    elseif action == 'SellJoker' or action == 'SellConsumable' then
        local n = (action == 'SellJoker') and ctx.joker_count or ctx.consumable_count
        if #ids ~= 1 or not is_unique_range(ids, n or 0) then return nil, 'out_of_range' end
        return res
    elseif action == 'UseConsumable' or action == 'PickPackCard' or action == 'BuyAndUse' then
        -- First the card itself, then the hand cards it is used on.
        local n = ctx.consumable_count
        if action == 'PickPackCard' then
            if phase ~= 'pack_opening' then return nil, 'wrong_phase' end
            n = ctx.pack_count
        elseif action == 'BuyAndUse' then
            if phase ~= 'shop' or #ids ~= 1 then return nil, 'bad_shop_slot' end
            n = ctx.shop_card_count
        end
        local targets = {}
        for i = 2, #ids do targets[#targets + 1] = ids[i] end
        if ids[1] < 1 or ids[1] > (n or 0) or #targets > 5 or not is_unique_range(targets, ctx.hand_count or 0) then
            return nil, 'out_of_range'
        end
        res.targets = targets
        return res
    end

    return nil, 'bad_action'
end

RA.proto = {
    parse_win_rate = parse_win_rate,
    parse_curve = parse_curve,
    parse_index_list = parse_index_list,
    is_permutation = is_permutation,
    parse_advice = parse_advice,
}
