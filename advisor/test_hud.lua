-- Headless LuaJIT test suite for Road to RL Advisor 0.3 ("通往底注 8 的夜路").
-- Validates public.lua + main.lua concatenated (exact Lovely patch shape) against mocked G & love.
-- No game launch, no real assets, no personal data.

local mod_dir = arg[1] or 'advisor/RoadAdvisor'
local dump_path = arg[2]

local function read_file(path)
    local f = assert(io.open(path, 'rb'))
    local data = f:read('*a')
    f:close()
    return data
end

-- ---- Mock LÖVE environment ----
local fs_files = {}
local fs_meta = {}
local draw_calls = 0
local drawn_texts = {}
local win_w, win_h = 1920, 1080
local now_time = 1000
local orig_os_time = os.time
os.time = function() return now_time end

local orig_update_calls = 0
local orig_mouse_calls = {}

local function make_font(px)
    return {
        px = px,
        getWidth = function(_, s)  -- Chinese characters are one em wide, the others about half
            local wide = select(2, tostring(s):gsub('[\228-\233][\128-\191][\128-\191]', ''))
            return (wide + (#tostring(s) - 3 * wide) * 0.55) * px
        end,
        getHeight = function() return px * 1.2 end,
    }
end

love = {
    filesystem = {
        getInfo = function(name)
            if not fs_files[name] then return nil end
            local m = fs_meta[name] or {}
            return { size = #fs_files[name], modtime = m.modtime or now_time }
        end,
        read = function(name) return fs_files[name] end,
        write = function(name, content)
            fs_files[name] = content
            fs_meta[name] = { modtime = now_time }
            return true
        end,
    },
    graphics = {
        origin = function() end,
        setShader = function() end,
        push = function() end,
        pop = function() end,
        getDimensions = function() return win_w, win_h end,
        newFont = function(a, b)
            if type(a) == 'string' then
                if a == 'resources/fonts/NotoSansSC-Bold.ttf' then return make_font(b or 14) end
                error('missing font: ' .. a)
            end
            return make_font(a or 14)
        end,
        getFont = function() return make_font(14) end,
        setFont = function() end,
        setColor = function() end,
        setLineWidth = function() end,
        rectangle = function() draw_calls = draw_calls + 1 end,
        circle = function() draw_calls = draw_calls + 1 end,
        line = function() draw_calls = draw_calls + 1 end,
        polygon = function() draw_calls = draw_calls + 1 end,
        print = function(txt)
            draw_calls = draw_calls + 1
            drawn_texts[#drawn_texts + 1] = tostring(txt)
        end,
    },
    update = function() orig_update_calls = orig_update_calls + 1 end,
    keypressed = function() end,
    mousepressed = function(x, y, b) orig_mouse_calls[#orig_mouse_calls + 1] = {'down', x, y, b} end,
    mousemoved = function(x, y) orig_mouse_calls[#orig_mouse_calls + 1] = {'move', x, y} end,
    mousereleased = function(x, y, b) orig_mouse_calls[#orig_mouse_calls + 1] = {'up', x, y, b} end,
    draw = function() end,
}

-- ---- Mock Balatro helpers ----
local click_log = {}

local function make_btn(id, button_name, func_name, visible)
    return {
        config = { id = id, button = button_name, func = func_name },
        states = { visible = visible ~= false },
        under_overlay = false,
        disable_button = false,
        children = {},
        VT = { x = 4, y = 4, w = 2, h = 1 },
        click = function(self)
            if self.config.button and not self.disable_button and self.states.visible and not self.under_overlay then
                if self.config.one_press then self.disable_button = true end
                click_log[#click_log + 1] = self.config.id or self.config.button
                if G.FUNCS[self.config.button] then
                    G.FUNCS[self.config.button](self)
                end
                return true
            end
            return false
        end,
    }
end

local function make_uibox(root_el, by_id)
    local map = by_id or {}
    return {
        UIRoot = root_el,
        get_UIE_by_ID = function(_, id) return map[id] end,
    }
end

local function make_area(cards, limit, area_type)
    local area = {
        cards = cards or {},
        highlighted = {},
        config = { card_limit = limit or 5, type = area_type or 'hand' },
        set_ranks = function(self)
            for i, c in ipairs(self.cards) do c.rank = i end
        end,
        align_cards = function(self)
            for i, c in ipairs(self.cards) do
                c.T.x = i * 2.0
                c.VT.x = c.T.x
            end
        end,
        unhighlight_all = function(self)
            for i = #self.highlighted, 1, -1 do
                local c = self.highlighted[i]
                if not (self == G.hand and c.ability and c.ability.forced_selection) then
                    c.highlighted = false
                    table.remove(self.highlighted, i)
                end
            end
        end,
        add_to_highlighted = function(self, card)
            if self.config.type == 'shop' then
                for _, old in ipairs(self.highlighted) do old.highlighted = false end
                self.highlighted = { card }
                card.highlighted = true
                if card.children and card.children.buy_button and card.children.buy_button.UIRoot then
                    card.children.buy_button.UIRoot.states.visible = true
                end
                return
            end
            self.highlighted[#self.highlighted + 1] = card
            card.highlighted = true
            if card.on_highlight then card.on_highlight() end
        end,
    }
    area:set_ranks()
    area:align_cards()
    return area
end

local function make_card(key, card_key, opts)
    opts = opts or {}
    local c = {
        config = {
            center = { key = key, set = opts.set or 'Default' },
            card_key = card_key,
        },
        facing = opts.facing or 'front',
        sprite_facing = opts.sprite_facing or 'front',
        debuff = opts.debuff or false,
        cost = opts.cost,
        sell_cost = opts.sell_cost,
        pinned = opts.pinned or false,
        edition = opts.edition and { type = opts.edition } or nil,
        seal = opts.seal,
        highlighted = false,
        ability = {
            set = opts.set or 'Default',
            perma_bonus = opts.perma_bonus or 0,
            forced_selection = opts.forced or false,
            consumeable = opts.consumeable or false,
            extra = opts.extra,
        },
        T = { x = opts.x or 1, y = 5, w = 1.4, h = 1.9 },
        VT = { x = opts.x or 1, y = 5, w = 1.4, h = 1.9 },
        children = {},
    }
    if opts.with_buy_button then
        local btn = make_btn(opts.buy_id or ('buy_' .. key), opts.buy_button or 'buy_from_shop', opts.buy_func or 'can_buy', false)
        btn.config.ref_table = c
        btn.config.one_press = true
        c.children.buy_button = make_uibox(btn, {})
    end
    return c
end

function get_blind_amount(ante)
    local tbl = { 300, 800, 2000, 5000, 11000, 20000, 35000, 50000 }
    return tbl[ante] or 300
end

function localize(args)
    if type(args) == 'table' and args.key == 'j_joker' then return '小丑' end
    if type(args) == 'table' and args.key == 'v_grabber' then return '抓取手' end
    if type(args) == 'table' and args.key == 'p_arcana_normal_1' then return '秘术包' end
    return 'ERROR'
end

local function reset_game()
    click_log = {}
    local c1 = make_card('c_base', 'S_A')
    local c2 = make_card('c_base', 'H_K')
    local c3 = make_card('m_stone', 'D_2')
    local c4 = make_card('c_base', 'C_T')
    local c5 = make_card('c_base', 'D_7')
    local j1 = make_card('j_joker', nil, { set = 'Joker', cost = 2, sell_cost = 1 })
    local j2 = make_card('j_greedy_joker', nil, { set = 'Joker', cost = 5, sell_cost = 2 })
    local play_btn = make_btn('play_button', 'play_cards_from_highlighted', 'can_play', true)
    play_btn.config.one_press = true
    local disc_btn = make_btn('discard_button', 'discard_cards_from_highlighted', 'can_discard', true)
    disc_btn.config.one_press = true

    local hand = make_area({ c1, c2, c3, c4, c5 }, 8, 'hand')
    local jokers = make_area({ j1, j2 }, 5, 'joker')
    local consumables = make_area({}, 2, 'consumeable')
    local deck = make_area({ make_card('c_base', 'S_2') }, 52, 'deck')
    local playing_cards = { c1, c2, c3, c4, c5, deck.cards[1] }
    for _, c in ipairs(hand.cards) do c.area = hand end
    deck.cards[1].area = deck

    local shop_j = make_card('j_joker', nil, { set = 'Joker', cost = 4, sell_cost = 2, with_buy_button = true, buy_func = 'can_buy', buy_button = 'buy_from_shop' })
    local shop_v = make_card('v_grabber', nil, { set = 'Voucher', cost = 10, sell_cost = 5, with_buy_button = true, buy_func = 'can_redeem', buy_button = 'redeem_from_shop' })
    local shop_p = make_card('p_arcana_normal_1', nil, { set = 'Booster', cost = 4, sell_cost = 2, with_buy_button = true, buy_func = 'can_open', buy_button = 'open_booster' })
    local shop_jokers = make_area({ shop_j }, 2, 'shop')
    local shop_vouchers = make_area({ shop_v }, 1, 'shop')
    local shop_booster = make_area({ shop_p }, 2, 'shop')
    shop_j.area = shop_jokers
    shop_v.area = shop_vouchers
    shop_p.area = shop_booster

    local next_btn = make_btn('next_round_button', 'toggle_shop', nil, true)
    next_btn.config.one_press = true
    local reroll_btn = make_btn('reroll_btn', 'reroll_shop', 'can_reroll', true)
    local shop_uibox = make_uibox({ children = { next_btn, reroll_btn } }, { next_round_button = next_btn })

    local sel_small = make_btn('select_blind_button', 'select_blind', nil, true)
    sel_small.config.one_press = true
    local skip_small = make_btn('skip_small_btn', 'skip_blind', 'hover_tag_proxy', true)
    skip_small.config.one_press = true
    local sel_boss = make_btn('select_blind_button', 'select_blind', nil, true)
    sel_boss.config.one_press = true

    local cash_btn = make_btn('cash_out_button', 'cash_out', nil, true)
    cash_btn.config.one_press = true
    local cash_uibox = make_uibox(cash_btn, { cash_out_button = cash_btn })

    G = {
        LANG = { font = { file = 'resources/fonts/NotoSansSC-Bold.ttf' } },
        STATES = {
            SELECTING_HAND = 1, HAND_PLAYED = 2, DRAW_TO_HAND = 3, GAME_OVER = 4,
            SHOP = 5, PLAY_TAROT = 6, BLIND_SELECT = 7, ROUND_EVAL = 8,
            TAROT_PACK = 9, PLANET_PACK = 10, MENU = 11, TUTORIAL = 12,
            SPLASH = 13, SANDBOX = 14, SPECTRAL_PACK = 15, DEMO_CTA = 16,
            STANDARD_PACK = 17, BUFFOON_PACK = 18, NEW_ROUND = 19,
        },
        STATE = 1,
        STATE_COMPLETE = true,
        SETTINGS = { paused = false },
        OVERLAY_MENU = nil,
        CONTROLLER = { locks = {}, dragging = {}, lock_input = false },
        TILESIZE = 20,
        TILESCALE = 4,
        ROOM = { T = { x = 0, y = 0 } },
        hand = hand,
        jokers = jokers,
        consumeables = consumables,
        play = { cards = {} },
        discard = { cards = {} },
        deck = deck,
        playing_cards = playing_cards,
        buttons = make_uibox({ children = { play_btn, disc_btn } }, { play_button = play_btn, discard_button = disc_btn }),
        shop = shop_uibox,
        shop_jokers = shop_jokers,
        shop_vouchers = shop_vouchers,
        shop_booster = shop_booster,
        blind_select = true,
        blind_select_opts = {
            small = make_uibox({ children = { sel_small, skip_small } }, { select_blind_button = sel_small }),
            big = make_uibox({ children = { sel_small } }, { select_blind_button = sel_small }),
            boss = make_uibox({ children = { sel_boss } }, { select_blind_button = sel_boss }),
        },
        round_eval = make_uibox({ children = {} }, {}),
        I = { UIBOX = { cash_uibox } },
        P_BLINDS = { bl_small = { mult = 1 }, bl_big = { mult = 1.5 }, bl_goad = { mult = 2 } },
        GAME = {
            selected_back = { effect = { center = { key = 'b_blue' } } },
            stake = 8, challenge = false, dollars = 12, chips = 0, skips = 0,
            blind_on_deck = 'Small', hands_played = 0, last_hand_played = '',
            last_tarot_planet = '', round = 1, bankrupt_at = 0, unused_discards = 0,
            interest_cap = 25, interest_amount = 1, discount_percent = 0, inflation = 0,
            boss_rerolled = false, rental_rate = 3, probabilities = { normal = 1 },
            starting_params = { ante_scaling = 1 }, used_vouchers = {},
            hands = { ['High Card'] = { chips = 5, mult = 1, played = 0, played_this_round = 0, level = 1, visible = true } },
            round_resets = {
                ante = 1, blind_ante = 1,
                blind_choices = { Small = 'bl_small', Big = 'bl_big', Boss = 'bl_goad' },
                blind_states = { Small = 'Select', Big = 'Upcoming', Boss = 'Upcoming' },
                blind_tags = { Small = 'tag_rare', Big = 'tag_double' },
            },
            current_round = {
                most_played_poker_hand = 'High Card', discards_left = 2, discards_used = 0,
                hands_left = 4, hands_played = 0, free_rerolls = 0, reroll_cost = 5, dollars = 6,
            },
            blind = {
                config = { blind = { name = 'Small Blind', key = 'bl_small', mult = 1 } },
                chips = 300, dollars = 3, disabled = false, boss = false,
            },
        },
        FUNCS = {
            can_play = function(e)
                e.config.button = (#G.hand.highlighted > 0 and #G.hand.highlighted <= 5) and 'play_cards_from_highlighted' or nil
            end,
            can_discard = function(e)
                e.config.button = (G.GAME.current_round.discards_left > 0 and #G.hand.highlighted > 0) and 'discard_cards_from_highlighted' or nil
            end,
            can_buy = function(e)
                local cost = e.config.ref_table.cost or 0
                e.config.button = (cost <= 0 or cost <= G.GAME.dollars - G.GAME.bankrupt_at) and 'buy_from_shop' or nil
            end,
            can_redeem = function(e)
                local cost = e.config.ref_table.cost or 0
                e.config.button = (cost <= G.GAME.dollars - G.GAME.bankrupt_at) and 'use_card' or nil
            end,
            can_open = function(e)
                local cost = e.config.ref_table.cost or 0
                e.config.button = (cost <= 0 or cost <= G.GAME.dollars - G.GAME.bankrupt_at) and 'use_card' or nil
            end,
            can_reroll = function(e)
                local cost = G.GAME.current_round.reroll_cost
                e.config.button = (cost == 0 or (G.GAME.dollars - G.GAME.bankrupt_at) >= cost) and 'reroll_shop' or nil
            end,
            hover_tag_proxy = function() error('must never call hover_tag_proxy!') end,
            play_cards_from_highlighted = function()
                G.last_played_count = #G.hand.highlighted
            end,
            discard_cards_from_highlighted = function()
                G.last_discarded_count = #G.hand.highlighted
            end,
            buy_from_shop = function(e) G.last_bought_key = e.config.ref_table.config.center.key end,
            use_card = function(e) G.last_used_key = e.config.ref_table.config.center.key end,
            reroll_shop = function() G.last_rerolled = true end,
            toggle_shop = function() G.last_left_shop = true end,
            select_blind = function() G.last_selected_blind = G.GAME.blind_on_deck end,
            skip_blind = function() G.last_skipped_blind = G.GAME.blind_on_deck end,
            cash_out = function() G.last_cashed_out = true end,
        },
    }
end

local RA
_G.__ROAD_ADVISOR_TEST_HOOK = function(mod) RA = mod end
local combined = read_file(mod_dir .. '/public.lua') .. '\n' .. read_file(mod_dir .. '/main.lua')
local chunk, load_err = loadstring(combined, 'RoadAdvisor_combined')
assert(chunk, 'compile error: ' .. tostring(load_err))
chunk()
assert(RA, 'test hook did not capture RA')

local passed = 0
local function check(cond, msg)
    assert(cond, 'FAIL: ' .. tostring(msg))
    passed = passed + 1
end

local function test(name, fn)
    reset_game()
    fs_files, fs_meta = {}, {}
    RA.app.state.autoplay = false
    RA.app.state.suggestion = nil
    RA.app.state.win_rate = nil
    RA.app.state.curve = nil
    RA.app.state.prev_written = nil
    RA.app.state.pending_ref = nil
    RA.app.state.phase = nil
    RA.app.state.last_game_ref = nil
    RA.app.state.last_run_ante = nil
    RA.app.state.last_run_round = nil
    RA.app.state.wait_age = 0
    RA.app.state.trans_age = 0
    RA.exec.clear_pending()
    RA.exec.reset_lock()
    RA.exec.cooldown = 0
    RA.hud.drag = nil
    RA.hud.wr_target, RA.hud.wr_display, RA.hud.wr_last_settled = nil, nil, nil
    RA.hud.delta_val, RA.hud.delta_timer = nil, 0
    RA.cfg.state = { x = nil, y = nil, collapsed = false, scale = 1.0, visible = true }
    win_w, win_h = 1920, 1080
    fn()
    print('PASS ' .. name)
end

local dumps = {}

-- A tarot in hand or in a pack, with the USE button that the game attaches when the card is highlighted.
local function with_use_button(card, func, button)
    card.on_highlight = function()
        local btn = make_btn('use_' .. card.config.center.key, nil, func, true)
        btn.config.ref_table = card
        G.FUNCS[func] = function(e) e.config.button = button end
        card.children.use_button = make_uibox({ config = {}, children = { btn } }, {})
    end
    return card
end

function open_pack()
    G.STATE = G.STATES.TAROT_PACK
    G.GAME.pack_choices = 1
    local a = with_use_button(make_card('c_strength', nil, { set = 'Tarot', consumeable = true }), 'can_use_consumeable', 'use_card')
    local b = with_use_button(make_card('c_hermit', nil, { set = 'Tarot', consumeable = true }), 'can_use_consumeable', 'use_card')
    G.pack_cards = make_area({ a, b }, 2, 'consumeable')
    local skip = make_btn('skip_pack', 'skip_booster', 'can_skip_booster', true)
    G.FUNCS.can_skip_booster = function(e) e.config.button = 'skip_booster' end
    G.FUNCS.skip_booster = function() G.last_skipped_pack = true end
    G.booster_pack = make_uibox({ config = {}, children = { skip } }, {})
end

-- 1. JSON encoder
test('json_encoder', function()
    check(RA.json.encode(RA.array({})) == '[]', 'empty array []')
    check(RA.json.encode({}) == '{}', 'empty object {}')
    check(RA.json.encode(RA.NULL) == 'null', 'NULL -> null')
    check(RA.json.encode(0/0) == 'null', 'NaN -> null')
    check(not RA.json.encode('a\nb'):find('\n', 1, true), 'no raw newline')
    check(RA.json.encode({ b = 2, a = 1 }) == '{"a":1,"b":2}', 'sorted keys')
end)

-- 2. All 4 phases snapshot + privacy
test('snapshots_four_phases', function()
    local s_hand, p_hand = RA.public.snapshot()
    check(p_hand == 'selecting_hand' and s_hand and not s_hand:find('\n', 1, true), 'selecting_hand')
    check(s_hand:find('"consumables":[]', 1, true), 'consumables []')
    check(not s_hand:find('"front":"D_2"', 1, true), 'stone omits front')
    dumps[#dumps + 1] = s_hand

    G.STATE = G.STATES.SHOP
    local s_shop, p_shop = RA.public.snapshot()
    check(p_shop == 'shop' and s_shop:find('"reroll_cost":5', 1, true), 'shop snapshot')
    check(s_shop:find('"hand":[]', 1, true) and s_shop:find('"blind":null', 1, true), 'shop empty hand & null blind')
    -- Unaffordable / full-slot shop cards still export
    G.GAME.dollars = 0
    G.jokers.config.card_limit = 2
    local s_poor = RA.public.snapshot()
    check(s_poor and s_poor:find('"key":"j_joker"', 1, true), 'unaffordable/full shop card exported')
    G.GAME.dollars = 12
    G.jokers.config.card_limit = 5
    dumps[#dumps + 1] = s_shop

    G.STATE = G.STATES.BLIND_SELECT
    local s_bs, p_bs = RA.public.snapshot()
    check(p_bs == 'blind_select' and s_bs:find('"blind":null', 1, true), 'blind_select snapshot')
    dumps[#dumps + 1] = s_bs

    G.STATE = G.STATES.ROUND_EVAL
    local s_re, p_re = RA.public.snapshot()
    check(p_re == 'round_eval' and s_re:find('"cash_out":6', 1, true), 'round_eval snapshot')
    dumps[#dumps + 1] = s_re

    open_pack()
    local s_pk, p_pk = RA.public.snapshot()
    check(p_pk == 'pack_opening' and s_pk:find('"choices_remaining":1', 1, true) and s_pk:find('"kind":"Arcana"', 1, true), 'pack snapshot')
    check(s_pk:find('"shop":{', 1, true), 'shop behind the pack stays known')
    dumps[#dumps + 1] = s_pk
end)

-- 3. Privacy & unsafe-state rejections
test('privacy_and_rejections', function()
    G.hand.cards[2].facing = 'back'
    local s, r = RA.public.snapshot()
    check(not s and r == 'transition', 'flip in progress')
    local h,j = G.hand.cards[2],G.jokers.cards[1]
    h.sprite_facing, j.facing, j.sprite_facing = 'back','back','back'
    s = assert(RA.public.snapshot())
    check(s:find('"face_down":true',1,true), 'stable back')
    dumps[#dumps + 1] = s
    local held = RA.public.zone(G.hand)[2]
    check(held.key == nil and held.front == nil and held.ability == nil, 'no hidden face')
    local conf = j.config
    j.config = nil
    check(RA.public.snapshot() == s, 'hidden Joker identity is not accessed')
    j.config = conf
    h.facing, h.sprite_facing, j.facing, j.sprite_facing = 'front','front','front','front'

    G.CONTROLLER.lock_input = true
    s, r = RA.public.snapshot()
    check(not s and r == 'locked', 'lock_input rejected')
    G.CONTROLLER.lock_input = false

    -- While a card is being sold it is still in its area. No snapshot until it is gone
    for _, change in ipairs({ { G.CONTROLLER.locks, 'selling_card', true }, { G.CONTROLLER, 'locked', true }, { G.GAME, 'STOP_USE', 1 },
                              { G.jokers.cards[1], 'dissolve', 0.4 }, { G.jokers.cards[1], 'removed', true } }) do
        local owner, key, value = change[1], change[2], change[3]
        owner[key] = value
        s, r = RA.public.snapshot()
        check(not s and RA.TRANSIENT_REASONS[r], 'no snapshot during ' .. key)
        owner[key] = nil
    end
    G.jokers.cards[1].dissolve = 0
    check(RA.public.snapshot(), 'a card that has settled is fine')

    G.GAME.challenge = 'c_1'
    s, r = RA.public.snapshot()
    check(not s and r == 'challenge', 'challenge rejected')
    G.GAME.challenge = false

    G.GAME.round_resets.ante = 9
    s, r = RA.public.snapshot()
    check(not s and r == 'ante_over_8', 'ante > 8 rejected')
    G.GAME.round_resets.ante = 1

    G.SETTINGS.paused = true
    s, r = RA.public.snapshot()
    check(not s and r == 'paused', 'paused rejected')
    G.SETTINGS.paused = false

    -- A pack that is still being dealt gives no snapshot
    G.STATE = G.STATES.TAROT_PACK
    G.pack_cards = nil
    s, r = RA.public.snapshot()
    check(not s and r == 'pack_loading', 'unfinished pack rejected')
    G.STATE = 1

    -- A card that was discarded face down must look undrawn, as in the game's own deck view
    local gone = G.playing_cards[2]
    gone.area, gone.ability.wheel_flipped = G.discard, true
    s = RA.public.snapshot()
    check(s:find('{"front":"H_K","key":"c_base","perma_bonus":0,"remaining":true}', 1, true), 'wheel-flipped card not revealed')
    gone.ability.wheel_flipped = nil
    s = RA.public.snapshot()
    check(s:find('{"front":"H_K","key":"c_base","perma_bonus":0,"remaining":false}', 1, true), 'seen card counted as drawn')

    -- Draw order never shows: another order of the pile gives the same bytes
    local before = RA.public.snapshot()
    local pc = G.playing_cards
    pc[1], pc[6] = pc[6], pc[1]
    G.GAME.pseudorandom = { seed = 'SECRET77', hashed_seed = 0.123 }
    check(RA.public.snapshot() == before and not before:find('SECRET77', 1, true), 'no order, no seed')
end)

-- 4. Protocol parser: 3-line, 2-line fallback, curve=, unknown key=value, rejections
test('advice_parser_and_curve', function()
    local ref, phase = RA.public.snapshot()
    local ctx = { hand_count = 5, joker_count = 2, discards_left = 2, shop_card_count = 1, shop_voucher_count = 1, shop_booster_count = 1, blind_on_deck = 'Small', can_skip_blind = true }

    local raw_curve = ref .. '\nPlayHand 1,3,5 \n0.37\ncurve=0.99,0.95,0.88,0.75,0.62,0.51,0.43,0.37\nmodel=v24\n'
    local adv = assert(RA.proto.parse_advice(raw_curve, ref, phase, ctx))
    check(adv.win_rate == 0.37 and adv.curve and #adv.curve == 8 and adv.curve[8] == 0.37, 'curve= parsed')

    -- Malformed curve ignored gracefully, unknown key=value ignored
    local adv_bad_curve = assert(RA.proto.parse_advice(ref .. '\nPlayHand 1,3 \n0.5\ncurve=0.9,0.8\nfoo=bar\n', ref, phase, ctx))
    check(adv_bad_curve.win_rate == 0.5 and adv_bad_curve.curve == nil, 'bad curve ignored')

    -- Legacy 2-line fallback
    local adv_leg = assert(RA.proto.parse_advice(ref .. '\nDiscard 2,4 \n', ref, phase, ctx))
    check(adv_leg.legacy and adv_leg.win_rate == nil, 'legacy 2-line')

    -- Rejections
    check(not RA.proto.parse_advice(ref .. '\r\nPlayHand 1 \n0.5\n', ref, phase, ctx), 'reject CRLF')
    check(not RA.proto.parse_advice(ref .. 'x\nPlayHand 1 \n0.5\n', ref, phase, ctx), 'reject stale ref')
    check(not RA.proto.parse_advice(ref .. '\nPlayHand 1 \n1.5\n', ref, phase, ctx), 'reject wr > 1')
    check(not RA.proto.parse_advice(ref .. '\nPlayHand 6 \n0.5\n', ref, phase, ctx), 'reject slot out of range')
    check(not RA.proto.parse_advice(ref .. '\nSellCard 1 \n0.5\n', ref, phase, ctx), 'reject unknown action')
    check(not RA.proto.parse_advice(ref .. '\nPlayHand 1 \n0.5\ngarbage_no_eq\n', ref, phase, ctx), 'reject garbage line')
    check(RA.proto.parse_advice(ref .. '\nSkip 0 \nNA\n', ref, phase, ctx).unsupported, 'Skip marked unsupported')
end)

-- 5. Executor: exact selection check, no mutation, joker reorder stops, 1-action-per-snapshot lock
test('exec_safety_and_sorting', function()
    G.jokers.cards[1].facing,G.jokers.cards[1].sprite_facing = 'back','back'
    G.hand.cards[1].facing,G.hand.cards[1].sprite_facing = 'back','back'
    local ref, phase = RA.public.snapshot()
    local ctx = { hand_count = 5, joker_count = 2, discards_left = 2 }
    local orig_j1, orig_j2 = G.jokers.cards[1], G.jokers.cards[2]

    -- Sorting is a step of its own: the jokers move, nothing is played, and the old snapshot is spent
    local j_adv = assert(RA.proto.parse_advice(ref .. '\nPlayHand 1,2 2,1\n0.6\n', ref, phase, ctx))
    check(RA.exec.begin(j_adv, 'auto'), 'sort begins')
    check(G.jokers.cards[1] == orig_j1, 'nothing moves before the commit')
    check(RA.exec.tick(0.3) == 'sorted', 'sorted')
    check(G.jokers.cards[1] == orig_j2 and G.jokers.cards[2] == orig_j1 and #click_log == 0, 'jokers swapped, no click')
    check(RA.public.snapshot() ~= ref and not RA.exec.begin(j_adv, 'auto'), 'old advice is void after sorting')

    -- Hand order through hand=, and a limit against sorting forever
    RA.exec.reset_lock()
    local href, hphase = RA.public.snapshot()
    local h_adv = assert(RA.proto.parse_advice(href .. '\nPlayHand 2,1 \n0.6\nhand=2,1,3,4,5\n', href, hphase, ctx))
    local first = G.hand.cards[1]
    check(RA.exec.begin(h_adv, 'auto') and RA.exec.tick(0.3) == 'sorted' and G.hand.cards[2] == first, 'hand sorted')
    RA.exec.reset_lock()
    href, hphase = RA.public.snapshot()
    h_adv = assert(RA.proto.parse_advice(href .. '\nPlayHand 2,1 \n0.6\nhand=2,1,3,4,5\n', href, hphase, ctx))
    local sok, serr = RA.exec.begin(h_adv, 'auto')
    check(not sok and serr == '请先按 2,1,3,4,5 调整手牌', 'third sort in a row asks for help: ' .. tostring(serr))
    RA.exec.sorts = 0
    check(not RA.proto.parse_advice(href .. '\nPlayHand 1 \n0.6\nhand=2,1\n', href, hphase, ctx), 'incomplete hand order refused')

    -- A pinned joker goes back to its place, so the wanted order fails instead of looping
    local real_align = G.jokers.align_cards
    G.jokers.align_cards = function(self) self.cards[1], self.cards[2] = self.cards[2], self.cards[1] end
    local pref2, pph2 = RA.public.snapshot()
    local p_adv = assert(RA.proto.parse_advice(pref2 .. '\nPlayHand 1,2 2,1\n0.6\n', pref2, pph2, ctx))
    check(RA.exec.begin(p_adv, 'auto') and RA.exec.tick(0.3) == 'failed', 'pinned joker stops')
    G.jokers.align_cards = real_align

    -- Forced selection not in recommended set -> exact highlight mismatch stops execution!
    G.hand.cards[4].ability.forced_selection = true
    G.hand.cards[4].highlighted = true
    G.hand.highlighted = { G.hand.cards[4] }
    local fref, fphase = RA.public.snapshot()
    local fadv = assert(RA.proto.parse_advice(fref .. '\nPlayHand 1,2 \n0.5\n', fref, fphase, ctx))
    local fok, ferr = RA.exec.begin(fadv, 'single')
    check(not fok and ferr:find('集合', 1, true), 'forced mismatch stops')
    -- With the forced card in the advice the selection is exact, and the card is not added twice
    local gadv = assert(RA.proto.parse_advice(fref .. '\nPlayHand 1,4 \n0.5\n', fref, fphase, ctx))
    check(RA.exec.begin(gadv, 'single') and #G.hand.highlighted == 2, 'forced card included once')
    RA.exec.clear_pending()
    G.hand.cards[4].ability.forced_selection = false
    G.hand.highlighted = {}
    G.hand.cards[4].highlighted = false

    -- Valid PlayHand executes once and locks exact snapshot (even for a different cmd!)
    local vref, vphase = RA.public.snapshot()
    local vadv = assert(RA.proto.parse_advice(vref .. '\nPlayHand 1,3,5 \n0.55\n', vref, vphase, ctx))
    check(RA.exec.begin(vadv, 'single'), 'begin PlayHand')
    check(RA.exec.tick(0.10) == 'committed' and G.last_played_count == 3, 'PlayHand clicked')
    local other_adv = assert(RA.proto.parse_advice(vref .. '\nDiscard 2,4 \n0.4\n', vref, vphase, ctx))
    check(not RA.exec.begin(other_adv, 'single'), 'same snapshot locked against ANY second action')

    -- Expired suggestion refuses to execute
    G.GAME.dollars = G.GAME.dollars + 1
    RA.exec.reset_lock()
    check(not RA.exec.begin(vadv, 'single'), 'stale suggestion refused')
end)

-- 6. Shop / Blind / CashOut checks
test('exec_shop_blind_eval', function()
    G.STATE = G.STATES.SHOP
    local sref, sphase = RA.public.snapshot()
    local sctx = { shop_card_count = 1, shop_voucher_count = 1, shop_booster_count = 1 }

    local buy = assert(RA.proto.parse_advice(sref .. '\nBuyCard 1 \n0.42\n', sref, sphase, sctx))
    check(RA.exec.begin(buy, 'single') and RA.exec.tick(0.10) == 'committed' and G.last_bought_key == 'j_joker', 'BuyCard ok')

    -- Unaffordable blocked
    RA.exec.reset_lock()
    G.GAME.dollars = 1
    local pref, pphase = RA.public.snapshot()
    local pbuy = assert(RA.proto.parse_advice(pref .. '\nBuyCard 1 \n0.2\n', pref, pphase, sctx))
    local ok, err = RA.exec.begin(pbuy, 'single')
    check(not ok and err == '金币不足', 'unaffordable blocked')

    -- Full slot blocked
    G.GAME.dollars = 20
    G.jokers.config.card_limit = 2
    local fref, fphase = RA.public.snapshot()
    local fbuy = assert(RA.proto.parse_advice(fref .. '\nBuyCard 1 \n0.2\n', fref, fphase, sctx))
    local fok, ferr = RA.exec.begin(fbuy, 'single')
    check(not fok and ferr == '没有空位', 'no space blocked')

    -- Reroll, NextRound, SkipBlind (never calls hover_tag_proxy!), SelectBlind, CashOut
    G.jokers.config.card_limit = 5
    local rr = assert(RA.proto.parse_advice(sref .. '\nRerollShop 0 \n0.35\n', sref, sphase, sctx))
    RA.exec.reset_lock()
    G.GAME.dollars = 12
    local sref2, sphase2 = RA.public.snapshot()
    rr = assert(RA.proto.parse_advice(sref2 .. '\nRerollShop 0 \n0.35\n', sref2, sphase2, sctx))
    check(RA.exec.begin(rr, 'single') and RA.exec.tick(0.05) == 'committed' and G.last_rerolled, 'Reroll ok')

    G.STATE = G.STATES.BLIND_SELECT
    local bref, bphase = RA.public.snapshot()
    local bctx = { blind_on_deck = 'Small', can_skip_blind = true }
    RA.exec.reset_lock()
    local sk = assert(RA.proto.parse_advice(bref .. '\nSkipBlind 0 \n0.6\n', bref, bphase, bctx))
    check(RA.exec.begin(sk, 'single') and RA.exec.tick(0.05) == 'committed' and G.last_skipped_blind == 'Small', 'SkipBlind safe')

    G.STATE = G.STATES.ROUND_EVAL
    local rref, rphase = RA.public.snapshot()
    RA.exec.reset_lock()
    local co = assert(RA.proto.parse_advice(rref .. '\nCashOut 0 \n0.65\n', rref, rphase, {}))
    check(RA.exec.begin(co, 'single') and RA.exec.tick(0.05) == 'committed' and G.last_cashed_out, 'CashOut ok')
end)

-- 6b. Packs, consumables and sales
test('exec_packs_consumables_sales', function()
    open_pack()
    local ref, phase = RA.public.snapshot()
    local ctx = { hand_count = 5, joker_count = 2, pack_count = 2, consumable_count = 0, shop_card_count = 1 }
    local adv = assert(RA.proto.parse_advice(ref .. '\nPickPackCard 1,4,5 \n0.7\n', ref, phase, ctx))
    check(#adv.targets == 2 and adv.targets[1] == 4, 'targets parsed')
    check(RA.exec.begin(adv, 'single') and RA.exec.tick(0.1) == 'committed', 'pack card used')
    check(G.last_used_key == 'c_strength' and #G.hand.highlighted == 2 and G.hand.highlighted[1] == G.hand.cards[4], 'on the right targets')
    check(not RA.proto.parse_advice(ref .. '\nPickPackCard 3 \n0.7\n', ref, phase, ctx), 'pack slot out of range')
    check(not RA.proto.parse_advice(ref .. '\nPickPackCard 1,4,4 \n0.7\n', ref, phase, ctx), 'double target refused')
    RA.exec.reset_lock()
    local skip = assert(RA.proto.parse_advice(ref .. '\nSkipPack 0 \n0.7\n', ref, phase, ctx))
    check(RA.exec.begin(skip, 'single') and RA.exec.tick(0.1) == 'committed' and G.last_skipped_pack, 'pack skipped')

    -- A use button that the game leaves disabled is never pressed
    RA.exec.reset_lock()
    G.last_used_key = nil
    G.pack_cards.cards[2].on_highlight = function()
        local btn = make_btn('use_off', nil, 'can_use_consumeable', true)
        btn.config.ref_table = G.pack_cards.cards[2]
        G.FUNCS.can_use_consumeable = function(e) e.config.button = nil end
        G.pack_cards.cards[2].children.use_button = make_uibox({ config = {}, children = { btn } }, {})
    end
    local off = assert(RA.proto.parse_advice(ref .. '\nPickPackCard 2 \n0.7\n', ref, phase, ctx))
    check(RA.exec.begin(off, 'single') and RA.exec.tick(0.7) == 'failed' and G.last_used_key == nil, 'disabled button respected')

    -- Sales go through the card's own sell button. Eternal cards are never offered up
    reset_game()
    RA.exec.reset_lock()
    local j = G.jokers.cards[2]
    j.facing, j.sprite_facing = 'back','back'
    j.on_highlight = function()
        local btn = make_btn('sell', nil, 'can_sell_card', true)
        btn.config.ref_table = j
        G.FUNCS.can_sell_card = function(e) e.config.button = 'sell_card' end
        G.FUNCS.sell_card = function(e) G.last_sold = e.config.ref_table.config.center.key end
        j.children.use_button = make_uibox({ config = {}, children = { btn } }, {})
    end
    ref, phase = RA.public.snapshot()
    local sell = assert(RA.proto.parse_advice(ref .. '\nSellJoker 2 \n0.7\n', ref, phase, ctx))
    check(RA.exec.begin(sell, 'single') and RA.exec.tick(0.1) == 'committed' and G.last_sold == 'j_greedy_joker', 'joker sold')
    RA.exec.reset_lock()
    j.ability.eternal = true
    ref, phase = RA.public.snapshot()
    sell = assert(RA.proto.parse_advice(ref .. '\nSellJoker 2 \n0.7\n', ref, phase, ctx))
    local ok, err = RA.exec.begin(sell, 'single')
    check(not ok and err == '永恒牌不能出售', 'eternal joker kept')
end)

-- 7. Autoplay lifecycle: default OFF, Esc rule, 8s lock timeout, new-run reset, disconnect, Skip, pack
test('autoplay_safety_lifecycle', function()
    check(RA.app.state.autoplay == false, 'default OFF')
    RA.app.poll(0.15)
    RA.app.poll(0.15)
    local ref = fs_files['road-advisor.json']:sub(1, -2)

    -- Esc passes through when autoplay OFF
    check(RA.app.keypressed('escape') == false, 'Esc passes through when autoplay OFF')

    -- Turn on autoplay with F10; Esc intercepts ONCE and stops autoplay
    check(RA.app.keypressed('f10') == true and RA.app.state.autoplay == true, 'F10 ON')
    check(RA.app.keypressed('escape') == true and RA.app.state.autoplay == false, 'Esc stops & intercepts')
    check(RA.app.keypressed('escape') == false, 'next Esc passes through')

    -- Disconnect (>5s) stops autoplay
    RA.app.keypressed('f10')
    for _ = 1, 45 do RA.app.poll(0.15) end
    check(RA.app.state.autoplay == false and RA.app.state.status:find('断线', 1, true), 'disconnect stops autoplay')

    -- 8-second lock timeout stops autoplay & does NOT retry
    fs_files['road-advice.txt'] = ref .. '\nPlayHand 1,2 \n0.50\n'
    fs_meta['road-advice.txt'] = { modtime = now_time }
    RA.app.poll(0.15)
    RA.app.keypressed('f10')
    for _ = 1, 10 do RA.app.poll(0.10) end
    local count_after_first = G.last_played_count
    check(count_after_first == 2 and RA.exec.lock_ref == ref, 'executed once & locked')
    for _ = 1, 90 do
        now_time = now_time -- keep file fresh
        fs_meta['road-advice.txt'] = { modtime = now_time }
        RA.app.poll(0.10)
    end
    check(RA.app.state.autoplay == false and RA.app.state.status:find('8 秒', 1, true), '8s timeout stops autoplay')
    check(#click_log == 1, 'never retried after 8s timeout')

    -- New run (different G.GAME table) resets autoplay & delta!
    RA.exec.reset_lock()
    RA.hud.wr_last_settled = 0.40
    RA.hud.delta_val = 2.5
    RA.hud.delta_timer = 2.0
    RA.app.keypressed('f10')
    check(RA.app.state.autoplay == true, 'autoplay back ON')
    G.GAME = { round_resets = { ante = 1 }, round = 1, selected_back = { effect = { center = { key = 'b_blue' } } }, stake = 8, current_round = { discards_left = 2, hands_left = 4, reroll_cost = 5, most_played_poker_hand = 'High Card' }, hands = {}, used_vouchers = {} }
    RA.app.poll(0.15)
    check(RA.app.state.autoplay == false and RA.hud.wr_last_settled == nil and RA.hud.delta_val == nil, 'new run resets autoplay & win-rate delta')

    -- Hieroglyph lowers the ante inside a run. A lower round is a new run
    reset_game()
    G.GAME.round_resets.ante, G.GAME.round = 4, 11
    RA.app.state.last_game_ref = nil
    RA.app.poll(0.15)
    RA.app.keypressed('f10')
    G.GAME.round_resets.ante = 3
    RA.app.poll(0.01)
    check(RA.app.state.autoplay == true, 'a lower ante alone keeps autoplay')
    G.GAME.round = 1
    RA.app.poll(0.01)
    check(RA.app.state.autoplay == false, 'a lower round stops autoplay')

    -- A stable back is a playable slot
    G.GAME.round = 11
    RA.app.poll(0.15)
    RA.app.keypressed('f10')
    G.hand.cards[2].facing = 'back'
    for _ = 1, 10 do RA.app.poll(0.13) end
    check(RA.app.state.autoplay == true, 'still waiting after 1.3 s')
    G.hand.cards[2].sprite_facing = 'back'
    for _ = 1, 4 do RA.app.poll(0.13) end
    local ref = assert(RA.public.snapshot())
    fs_files['road-advice.txt'] = ref .. '\nDiscard 2 \n0.7\n'
    for _ = 1, 14 do RA.app.poll(0.13) end
    check(G.last_discarded_count == 1, 'autoplay discards a stable back')
end)

-- 8. road-hud.txt corrupt recovery, drag clamp, collapse persist, multi-aspect draw
test('hud_road_ui_and_cfg', function()
    -- Corrupt road-hud.txt falls back cleanly to defaults
    fs_files['road-hud.txt'] = 'autoplay=true\nbroken@@@\nscale=999\nx=-50\ncollapsed=maybe\n'
    fs_meta['road-hud.txt'] = { modtime = now_time }
    RA.cfg.load()
    check(RA.cfg.state.collapsed == false and RA.cfg.state.scale == 1.0 and RA.cfg.state.x == nil and RA.app.state.autoplay == false, 'corrupt cfg uses defaults')

    -- Valid curve + 0.4s rolling animation & delta badge
    RA.app.state.phase = 'selecting_hand'
    RA.app.state.curve = {0.99,0.95,0.88,0.75,0.62,0.51,0.43,0.37}
    RA.app.poll(0.15)
    local ref = select(1, RA.public.snapshot())
    fs_files['road-advice.txt'] = ref .. '\nPlayHand 1,3,5 \n0.37\ncurve=0.99,0.95,0.88,0.75,0.62,0.51,0.43,0.37\n'
    fs_meta['road-advice.txt'] = { modtime = now_time }
    RA.app.poll(0.15)
    RA.app.poll(0.15)
    RA.app.poll(0.15)

    -- Check 1280x720, 1920x1080, 2560x1440, and 21:9 (2560x1080)
    for _, res in ipairs({ {1280,720}, {1920,1080}, {2560,1440}, {2560,1080} }) do
        win_w, win_h = res[1], res[2]
        drawn_texts = {}
        RA.hud.draw(love.graphics)
        local joined = table.concat(drawn_texts, '\n')
        check(joined:find('预估通关率 · 未校准', 1, true), 'uncalibrated subtitle at ' .. res[1] .. 'x' .. res[2])
        check(joined:find('出牌', 1, true) and joined:find('左起第 1 3 5 张', 1, true), 'direct Chinese action at ' .. res[1])
        check(joined:find('37%', 1, true), 'hero 37% win rate')
    end

    check(RA.fmt.format_win_rate_hero(0.998) == '>99%' and RA.fmt.format_win_rate_hero(1) == '>99%' and RA.fmt.format_win_rate_hero(0.002) == '<1%'
        and RA.fmt.format_win_rate_hero(0.985) == '99%' and RA.fmt.format_win_rate_hero(0 / 0) == '--', 'never certain, never NaN')
    -- The label follows the worker's own statement about the estimate
    for basis, label in pairs({ sim = '模拟校准', outside = '训练外牌组', raw = '未校准' }) do
        RA.app.state.basis = basis
        drawn_texts = {}
        RA.hud.draw(love.graphics)
        check(table.concat(drawn_texts, '\n'):find(label, 1, true), 'label for ' .. basis)
    end
    -- While the next answer is computed the old number is marked as old, and there is no advice
    G.GAME.dollars = G.GAME.dollars + 1
    RA.app.poll(0.15)
    drawn_texts = {}
    RA.hud.draw(love.graphics)
    local waiting = table.concat(drawn_texts, '\n')
    check(waiting:find('更新中', 1, true) and waiting:find('37%', 1, true) and RA.app.state.suggestion == nil, 'old estimate marked')
    -- No estimate at all shows as --
    local nref = RA.public.snapshot()
    fs_files['road-advice.txt'] = nref .. '\nPlayHand 1 \nNA\nbasis=none\n'
    fs_meta['road-advice.txt'] = { modtime = now_time }
    RA.app.poll(0.15)
    RA.app.poll(0.15)
    drawn_texts = {}
    RA.hud.draw(love.graphics)
    waiting = table.concat(drawn_texts, '\n')
    check(waiting:find('--', 1, true) and waiting:find('暂无', 1, true) and not waiting:find('%%'), 'missing estimate shows --')

    -- Drag clamps & persists to road-hud.txt
    win_w, win_h = 1280, 720
    local lay = RA.hud.layout(win_w, win_h)
    check(RA.app.mousepressed(10, 10, 1) == false, 'outside click passes through')
    check(RA.app.mousepressed(lay.x + 20, lay.y + 10, 1) == true, 'header drag starts')
    RA.app.mousemoved(5000, -300)
    RA.app.mousereleased(5000, -300, 1)
    local after = RA.hud.layout(win_w, win_h)
    check(after.x <= win_w - after.pw - after.margin and after.y >= after.margin, 'drag clamped on screen')
    check(fs_files['road-hud.txt'] and not fs_files['road-hud.txt']:find('autoplay', 1, true), 'road-hud.txt saved without autoplay')

    -- Collapse persists & reloads
    RA.app.mousepressed(after.btns.collapse.x + 2, after.btns.collapse.y + 2, 1)
    check(RA.cfg.state.collapsed == true, 'collapsed')
    RA.hud.draw(love.graphics)
    RA.cfg.state.collapsed = false
    RA.cfg.load()
    check(RA.cfg.state.collapsed == true, 'collapsed restored from road-hud.txt')

    -- Error inside love.draw caught by pcall & stops autoplay
    RA.app.state.autoplay = true
    local real_draw = RA.hud.draw
    RA.hud.draw = function() error('boom') end
    love.draw()
    RA.hud.draw = real_draw
    check(RA.app.state.autoplay == false, 'draw error caught & stops autoplay')
end)

-- 9. The two models: default, F7, click, the file changed from outside, advice of the other model
test('model_switch', function()
    reset_game()
    RA.exec.reset_lock()
    RA.cfg.state.collapsed, RA.cfg.state.visible = false, true
    fs_files['road-model.txt'], fs_meta['road-model.txt'] = nil, nil
    check(RA.model.read() == 'single', 'single is the default')
    for _, junk in ipairs({ '', 'best\n', '../x', ('a'):rep(100), 'average single' }) do
        fs_files['road-model.txt'] = junk
        fs_meta['road-model.txt'] = { modtime = now_time, size = #junk }
        check(RA.model.read() == 'single', 'unreadable choice keeps the default')
        RA.model.choice = 'average'
        check(RA.model.read() == 'average', 'unreadable choice keeps the current one')
        RA.model.choice = 'single'
    end
    fs_files['road-model.txt'], fs_meta['road-model.txt'] = 'single\n', { modtime = now_time, size = 7 }

    local function answer(model)
        local ref = RA.public.snapshot()
        fs_files['road-advice.txt'] = ref .. '\nPlayHand 1 \n0.60\nbasis=raw\nmodel=' .. model .. '\n'
        fs_meta['road-advice.txt'] = { modtime = now_time }
        for _ = 1, 3 do RA.app.poll(0.13) end
    end
    answer('single')
    check(RA.app.state.suggestion ~= nil, 'advice of the chosen model counts')
    answer('average')
    check(RA.app.state.suggestion == nil and RA.app.state.win_rate == nil, 'advice of the other model does not')
    answer('single')

    -- F7 stops autoplay, drops the advice and leaves the choice for the bridge
    RA.app.keypressed('f10')
    check(RA.app.state.autoplay == true, 'autoplay on')
    local before = #click_log
    check(RA.app.keypressed('f7') == true, 'F7 taken')
    check(RA.app.state.autoplay == false and RA.exec.pending == nil and RA.app.state.suggestion == nil, 'switching stops everything')
    check(RA.model.choice == 'average' and fs_files['road-model.txt'] == 'average\n', 'choice saved')
    fs_meta['road-model.txt'] = { modtime = now_time, size = 8 }
    for _ = 1, 5 do RA.app.poll(0.13) end
    check(#click_log == before and RA.app.state.suggestion == nil, 'old advice is never carried out')
    answer('average')
    check(RA.app.state.suggestion ~= nil and RA.app.state.autoplay == false, 'new advice, autoplay stays off')
    win_w, win_h = 1920, 1080
    drawn_texts = {}
    RA.hud.draw(love.graphics)
    check(table.concat(drawn_texts, '\n'):find('平均权重', 1, true), 'panel names the model')

    -- A click on the label
    local lay = RA.hud.layout(win_w, win_h)
    local b = lay.btns.model
    check(b.y > lay.y and b.y + b.h <= lay.btns.step.y, 'label above the buttons')
    RA.app.mousepressed(b.x + 2, b.y + 2, 1)
    check(RA.model.choice == 'single' and fs_files['road-model.txt'] == 'single\n', 'click switches back')
    fs_meta['road-model.txt'] = { modtime = now_time, size = 7 }

    -- Switch-Model outside the game
    answer('single')
    RA.app.keypressed('f10')
    fs_files['road-model.txt'], fs_meta['road-model.txt'] = 'average\n', { modtime = now_time, size = 8 }
    RA.app.poll(0.13)
    check(RA.model.choice == 'average' and RA.app.state.autoplay == false, 'outside change noticed')

    -- No switch in menus, and a choice that cannot be saved changes nothing
    G.SETTINGS.paused = true
    check(RA.app.keypressed('f7') == false and RA.model.choice == 'average', 'no switch in the menu')
    G.SETTINGS.paused = false
    local write = love.filesystem.write
    love.filesystem.write = function() return false end
    RA.app.keypressed('f7')
    love.filesystem.write = write
    check(RA.model.choice == 'average' and RA.app.state.status:find('无法保存', 1, true), 'unsaved choice is refused')
end)

-- 10. Optional JSON dump for Python validation
if dump_path and #dumps > 0 then
    local f = assert(io.open(dump_path, 'wb'))
    for _, line in ipairs(dumps) do f:write(line, '\n') end
    f:close()
end

os.time = orig_os_time
print(string.format('ALL_OK checks=%d', passed))
