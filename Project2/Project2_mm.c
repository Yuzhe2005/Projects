/**
 * @file mm.c
 * @brief A 64-bit struct-based implicit free list memory allocator
 *
 * 15-213: Introduction to Computer Systems
 *
 * TODO: The following code is a malloc simulation using segregated list. At the
 *begining, we first initialize a heap, and extend the heap whenever we don't
 *have any free space to use in our heap. The heap is consisted of many blocks,
 *each block is marked as allocated or non allocated. Allocated blocks only have
 *a header and a payload, free blocks have a header, a footer, a prev pointer,
 *and a next pointer. The header and footer of each block store almost the same
 *information (including the block size and allocation status), except that the
 *header also stores information about whether the previous block in the heap is
 *a mini block and whether the previous block is allocated or not. Mini blocks
 *only have a header and a next pointer, so implementations like insert or
 * delete a mini block from the free list differ from regular free blocks.
 *
 * We also have a free list to store all free blocks we have. Since we are using
 *seglist strategy, we partition all our free blocks into many different
 *classes. This strategy increases overall performance since whenever we need to
 *search for a specific block or we need to find a free block with a specific
 *size, we don't need to seach all free blocks and instead we can just search
 *free blocks in the corresponding class or larger classes. The prev pointer in
 *each block points to the previous block in the free list and the next pointer
 *points to the next block in the free list.
 *
 * When we want to allocate space for storing data, we first find whether there
 *are large enough free blocks in our heap, if there are, then we can use the
 *block and decide whether we need to split the block if there are too much
 *internal fragmentation If we can't find any usable free blocks, then we extend
 *the heap.
 *
 * To reduce internal and external fragmentations, whenever we free a block, we
 *need to check whether there are contiguous free blocks on the heap and combine
 *free blocks if there are. We also need to split blocks into smaller blocks if
 *the block size is too large.
 *************************************************************************
 *
 * ADVICE FOR STUDENTS.
 * - Step 0: Please read the writeup!
 * - Step 1: Write your heap checker.
 * - Step 2: Write contracts / debugging assert statements.
 * - Good luck, and have fun!
 *
 *************************************************************************
 *
 * @author Yuzhe Wang <yuzhew@andrew.cmu.edu>
 */

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "memlib.h"
#include "mm.h"

/* Do not change the following! */

#ifdef DRIVER
/* create aliases for driver tests */
#define malloc mm_malloc
#define free mm_free
#define realloc mm_realloc
#define calloc mm_calloc
#define memset mem_memset
#define memcpy mem_memcpy
#endif /* def DRIVER */

/* You can change anything from here onward */

/*
 *****************************************************************************
 * If DEBUG is defined (such as when running mdriver-dbg), these macros      *
 * are enabled. You can use them to print debugging output and to check      *
 * contracts only in debug mode.                                             *
 *                                                                           *
 * Only debugging macros with names beginning "dbg_" are allowed.            *
 * You may not define any other macros having arguments.                     *
 *****************************************************************************
 */
#ifdef DEBUG
/* When DEBUG is defined, these form aliases to useful functions */
#define dbg_requires(expr) assert(expr)
#define dbg_assert(expr) assert(expr)
#define dbg_ensures(expr) assert(expr)
#define dbg_printf(...) ((void)printf(__VA_ARGS__))
#define dbg_printheap(...) print_heap(__VA_ARGS__)
#else
/* When DEBUG is not defined, these should emit no code whatsoever,
 * not even from evaluation of argument expressions.  However,
 * argument expressions should still be syntax-checked and should
 * count as uses of any variables involved.  This used to use a
 * straightforward hack involving sizeof(), but that can sometimes
 * provoke warnings about misuse of sizeof().  I _hope_ that this
 * newer, less straightforward hack will be more robust.
 * Hat tip to Stack Overflow poster chqrlie (see
 * https://stackoverflow.com/questions/72647780).
 */
#define dbg_discard_expr_(...) ((void)((0) && printf(__VA_ARGS__)))
#define dbg_requires(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_assert(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_ensures(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_printf(...) dbg_discard_expr_(__VA_ARGS__)
#define dbg_printheap(...) ((void)((0) && print_heap(__VA_ARGS__)))
#endif

/* Basic constants */

typedef uint64_t word_t;

/** @brief Word and header size (bytes) */
static const size_t wsize = sizeof(word_t);

/** @brief Double word size (bytes) */
static const size_t dsize = 2 * wsize;

/** @brief mini block size (bytes) */
static const size_t mini_block_size = dsize;

/**
 * TODO: explain what chunksize is
 *@brief chunksize is the default size of increament when extending the heap
 */
static const size_t chunksize = (1 << 12);

/**
 * TODO: explain what alloc_mask is
 *@brief alloc_mask is used to get allocted bit from the header or footer
 */
static const word_t alloc_mask = 0x1;

/** @brief prev_alloc_mask is used to get the allocation status of the previous
 * block from the header */
static const word_t prev_alloc_mask = 0x2;

/** @brief mini_block_mask is used to know whether the previous block is a
 * mini_block or not from the header*/
static const word_t mini_block_mask = 0x4;
/**
 * TODO: explain what size_mask is
 *@brief size_mask is used to get the size from the header or footer
 */
static const word_t size_mask = ~(word_t)0xF;

/** @brief For every block, we need a header, footer is written inside payload.
When implementing the free list, we need pointer pointing to the previous block
and a pointer pointing to the next block. The two pointers share memories with
payload. When the block is in free status, then prev and next store the address
of previous and next blocks nin free list. When the block is allocated, then
prev and next no longer stores the address and they become part of the payload.
we don't define footer inside our struct since footer is the last block of
payload and there should not be any struct fields after payload. Allocated
blocks don't have footer while free blocks have footer since we need the size
stored in the footer to coalesce.
**/
typedef struct block {
    /** @brief Header contains size + allocation flag + previous block allcation
       flag +
              + mini block flag */
    word_t header;
    /**
     * @brief A pointer to the block payload.
     */

    union { // the two pointers and payload share the same memory.
        struct {
            struct block *next; // points to the next block in the free list
            struct block *prev; // points to the previous block in the free list
        };
        char payload[0]; // payload used to store data
    };
} block_t;

/* Global variables */

/** @brief Pointer points to the first block in the heap */
static block_t *heap_start = NULL;

/*
 *****************************************************************************
 * The functions below are short wrapper functions to perform                *
 * bit manipulation, pointer arithmetic, and other helper operations.        *
 *                                                                           *
 * We've given you the function header comments for the functions below      *
 * to help you understand how this baseline code works.                      *
 *                                                                           *
 * Note that these function header comments are short since the functions    *
 * they are describing are short as well; you will need to provide           *
 * adequate details for the functions that you write yourself!               *
 *****************************************************************************
 */

/*
 * ---------------------------------------------------------------------------
 *                        BEGIN SHORT HELPER FUNCTIONS
 * ---------------------------------------------------------------------------
 */

/**
 * @brief Returns the maximum of two integers.
 * @param[in] x
 * @param[in] y
 * @return `x` if `x > y`, and `y` otherwise.
 */
static size_t max(size_t x, size_t y) {
    return (x > y) ? x : y;
}

/**
 * @brief Rounds `size` up to next multiple of n
 * @param[in] size
 * @param[in] n
 * @return The size after rounding up
 */
static size_t round_up(size_t size, size_t n) {
    return n * ((size + (n - 1)) / n);
}

/**
 * @brief Packs the `size` and `alloc` of a block into a word suitable for
 *        use as a packed value.
 *
 * Packed values are used for both headers and footers.
 *
 * The allocation status is packed into the lowest bit of the word.
 *
 * @param[in] size The size of the block being represented
 * @param[in] alloc True if the block is allocated
 * @return The packed value
 */
static word_t pack(size_t size, bool alloc) {
    word_t word = size;
    if (alloc) {
        word |= alloc_mask;
    }
    return word;
}

/**
 * @brief Extracts the size represented in a packed word.
 *
 * This function simply clears the lowest 4 bits of the word, as the heap
 * is 16-byte aligned.
 *
 * @param[in] word
 * @return The size of the block represented by the word
 */
static size_t extract_size(word_t word) {
    return (word & size_mask);
}

/**
 * @brief Extracts the size of a block from its header.
 * @param[in] block A block in the heap
 * @return The size of the block
 */
static size_t get_size(block_t *block) {
    return extract_size(block->header);
}

/**
 * @brief Given a payload pointer, returns a pointer to the corresponding
 *        block.
 * @param[in] bp A pointer to a block's payload
 * @return The corresponding block
 */
static block_t *payload_to_header(void *bp) {
    return (block_t *)((char *)bp - offsetof(block_t, payload));
}

/**
 * @brief Given a block pointer, returns a pointer to the corresponding
 *        payload.
 * @param[in] block  A block in the heap
 * @return A pointer to the block's payload
 * @pre The block must be a valid block, not a boundary tag.
 */
static void *header_to_payload(block_t *block) {
    dbg_requires(get_size(block) != 0);
    return (void *)(block->payload);
}

/**
 * @brief Given a block pointer, returns a pointer to the corresponding
 *        footer.
 * @param[in] block  A block in the heap
 * @return A pointer to the block's footer
 * @pre The block must be a valid block, not a boundary tag.
 */
static word_t *header_to_footer(block_t *block) {
    dbg_requires(get_size(block) != 0 &&
                 "Called header_to_footer on the epilogue block");
    return (word_t *)(block->payload + get_size(block) - dsize);
}

/**
 * @brief Given a block footer, returns a pointer to the corresponding
 *        header.
 *
 * The header is found by subtracting the block size from
 * the footer and adding back wsize.
 *
 * If the prologue is given, then the footer is return as the block.
 *
 * @param[in] footer A pointer to the block's footer
 * @return A pointer to the start of the block
 */
static block_t *footer_to_header(word_t *footer) {
    size_t size = extract_size(*footer);
    if (size == 0) {
        return (block_t *)footer;
    }
    return (block_t *)((char *)footer + wsize - size);
}

/**
 * @brief Returns the payload size of a given block.
 *
 * The payload size is equal to the entire block size minus the sizes of the
 * block's header and footer.
 *
 * @param[in] block  A block in the heap
 * @return The size of the block's payload
 */
static size_t get_payload_size(block_t *block) {
    size_t asize = get_size(block);
    return asize - wsize;
}

/**
 * @brief Returns the allocation status of a given header value.
 *
 * This is based on the lowest bit of the header value.
 *
 * @param[in] word
 * @return The allocation status correpsonding to the word
 */
static bool extract_alloc(word_t word) {
    return (bool)(word & alloc_mask);
}

/**
 * @brief  Returns the allocation status of the previous block
 * @param[in] word
 * @return The allocation status of the previous block on the heap
 */
static bool extract_prev_alloc(word_t word) {
    return (bool)(word & prev_alloc_mask);
}

/**
 * @brief Returns whether the previous block is a mini block or not
 * @param[in] word
 * @return Whether the previous block is mini or not
 */
static bool extract_prev_mini(word_t word) {
    return (bool)(word & mini_block_mask);
}
/**
 * @brief Returns the allocation status of a block, based on its header.
 * @param[in] block A block in the heap
 * @return The allocation status of the block
 */
static bool get_alloc(block_t *block) {
    return extract_alloc(block->header);
}

/**
 * @brief Returns the allocation status of the previous block, based on current
 * header.
 * @param[in] block  A block in the heap
 * @return The allocation status of the previous block on the heap
 */
static bool get_prev_alloc(block_t *block) {
    return extract_prev_alloc(block->header);
}

/**
 * @brief Returns whether the previous block is a mini block or not, based on
 * current header.
 * @param[in] block  A block in the heap
 * @return Whether the previous block on the heap is a mini block or not
 */
static bool get_prev_mini(block_t *block) {
    return extract_prev_mini(block->header);
}

/**
 * @brief Writes an epilogue header at the given address.
 *
 * The epilogue header has size 0, and is marked as allocated.
 *
 * @param[out] block The location to write the epilogue header
 */
static void write_epilogue(block_t *block) {
    dbg_requires(block != NULL);
    dbg_requires((char *)block == (char *)mem_heap_hi() - 7);
    block->header = pack(0, true);
}

/**
 * @brief Finds the next consecutive block on the heap.
 *
 * This function accesses the next block in the "implicit list" of the heap
 * by adding the size of the block.
 *
 * @param[in] block A block in the heap
 * @return The next consecutive block on the heap
 * @pre The block is not the epilogue
 */
static block_t *find_next(block_t *block) {
    dbg_requires(block != NULL);
    dbg_requires(get_size(block) != 0 &&
                 "Called find_next on the last block in the heap");
    return (block_t *)((char *)block + get_size(block));
}

/**
 * @brief Finds the footer of the previous block on the heap.
 * @param[in] block A block in the heap
 * @return The location of the previous block's footer
 */
static word_t *find_prev_footer(block_t *block) {
    // Compute previous footer position as one word before the header
    return &(block->header) - 1;
}

/**
 * @brief Finds the previous consecutive block on the heap.
 *
 * This is the previous block in the "implicit list" of the heap.
 *
 * The position of the previous block is found by reading the previous
 * block's footer to determine its size, then calculating the start of the
 * previous block based on its size.
 *
 * @param[in] block A block in the heap
 * @return The previous consecutive block in the heap.
 * @pre The block is not the prologue
 */
static block_t *find_prev(block_t *block) {
    dbg_requires(block != NULL);
    dbg_requires(get_size(block) != 0 &&
                 "Called find_prev on the first block in the heap");
    word_t *footerp = find_prev_footer(block);
    return footer_to_header(footerp);
}

/**
 * @brief Finds the previous mini block on the heap, since mini block doesn't
 * have footers and the size of mini blocks are fixed, we can find the previous
 * mini block by substracting the size of the mini block.
 * @param[in] block A block in the heap
 * @return The previous mini block in the heap
 */
static block_t *find_prev_mini(block_t *block) {
    return (block_t *)((char *)block - mini_block_size);
}

/**
 * @brief Pack the size, allocation status of the current block, allocation
 * status of the previous block allocation status, and previous mini block bit
 * together. The previous block allocation status and previous mini block bit
 * are took from the old header.
 * @param[in] block A block in the heap
 * @return The packed value that will be stored in the header of a block.
 */
static word_t new_pack(word_t header, size_t size, bool alloc) {
    size_t a_mask = header & prev_alloc_mask;
    size_t m_mask = header & mini_block_mask;
    return size | m_mask | a_mask | alloc;
}

/**
 * @brief Writes a block starting at the given address. We need to write a
 * footer only if the block is allocated. If the block is allocated, we also
 * need to change the header value of the next block on the heap to show whether
 * the current block is allocated or not.
 *
 * TODO: Are there any preconditions or postconditions?
 *
 * @param[out] block The location to begin writing the block header
 * @param[in] size The size of the new block
 * @param[in] alloc The allocation status of the new block
 */
static void write_block(block_t *block, size_t size, bool alloc) {
    dbg_requires(block != NULL);
    dbg_requires(size > 0);
    block->header = new_pack(block->header, size,
                             alloc); // new pack function to avoid overwriting.
    if (!alloc && size > mini_block_size) // if free, then we have a footer. If
                                          // not, then no footer
    {
        word_t *footerp = header_to_footer(block);
        *footerp = new_pack(block->header, size, alloc);
    }

    block_t *nxt = find_next(block);
    if (alloc)
        nxt->header |= prev_alloc_mask;
    else
        nxt->header &= (~prev_alloc_mask);
    /*change the 2nd lowest bit of the next header to record the allocation
    status of the current block*/

    if (size == mini_block_size)
        nxt->header |= mini_block_mask;
    else
        nxt->header &= (~mini_block_mask);
    /*change the 3rd lowest bit of the next header to record whether the
    current block is a mini or not */

    // dbg_ensures(block != NULL);
    // dbg_ensures(get_alloc(block) == alloc);
}

/*
 * ---------------------------------------------------------------------------
 *                        END SHORT HELPER FUNCTIONS
 * ---------------------------------------------------------------------------
 */

/******** The remaining content below are helper and debug routines ********/

static block_t *root[14]; // all roots for seglist (13 lists)

/**
 *@brief Determine which partition group block_size belongs to in our seg free
 *list.
 *@param[in] block_size
 *@return The index of root
 */
static size_t get_rootpos(size_t block_size) {
    size_t res = 0;
    while (block_size > mini_block_size && res < 13) {
        res++;
        block_size = (block_size + 1) >> 1;
    }

    return res;
}

/**
 *@brief insert blocks in our seg free list. There are two cases
 *@param[in] block
 *@return N/A, but inserted the block in our seg free list in LIFO order.
 */
static void insert(block_t *block) {
    dbg_requires(block != NULL);
    size_t idx = get_rootpos(get_size(block)); // find the specific free list.

    /*First case: the free list is empty, then we initialize the free list*/
    if (root[idx] == NULL) {
        if (idx != 0) {
            block->prev = NULL; // initialize
            block->next = NULL; // initialize
            root[idx] = block;
        } else // mini block free list
        {
            block->next = NULL; // initialize
            root[0] = block;    // combine later
        }
    }

    /*Second case: the free is not empty, then we add the block to the front of
    the free list.*/
    else {
        if (idx != 0) {
            block->next = root[idx];
            root[idx]->prev = block;
            block->prev = NULL;
            root[idx] = block;
        } else // mini block free list
        {
            block->next = root[0];
            root[0] = block; // combine later
        }
    }
}

/**
 *@brief remove the block from our seg free list. There are several cases. We
 *also need to consider mini block free list since mini free blocks doesn't have
 *prev pointers.
 *
 *@param[in] block A block in the heap
 *@return N/A, but deleted the block in our seg free list in LIFO order.
 */
static void remove_block(block_t *block) {
    // dbg_requires(block != NULL);
    size_t idx = get_rootpos(get_size(block)); // find the specific free list.

    /*First case: the free list is empty, even though this case will never
     * happen*/
    if (root[idx] == NULL)
        return;

    if (idx == 0) // mini block free list case
    {
        if (root[idx] == block) // if the block is at the beginning
        {
            root[idx] = block->next;
            return;
        }

        block_t *prev = root[idx];
        for (block_t *cur = root[idx]->next; cur != NULL; cur = cur->next)
        // traverse the whole mini block free list and delete it.
        {
            if (cur == block) {
                prev->next = cur->next;
                return;
            }
            prev = cur;
        }
    } else {
        /*Second case: the free list only has one element. Then we just delete
         * it.*/
        if (block->prev == NULL && block->next == NULL) {
            root[idx] = NULL;
        }

        /*Third case: the block we want to remove is the first element of the
           free list*/
        else if (block->prev == NULL) {
            root[idx] = root[idx]->next;
            root[idx]->prev = NULL;
        }

        /*Forth case: the block we want to remove is the last element of the
           free list.*/
        else if (block->next == NULL) {
            block->prev->next = NULL;
        }

        /*Fifth case: the block is in the middle of the free list, then we just
        connect its previous and the next block in the free list.*/
        else {
            block->prev->next = block->next;
            block->next->prev = block->prev;
        }
    }
}

/**
 * @brief The function coalesce continuous free blocks in the heap. We need to
 * consider the previous block and the next block on the heap. Threr are
 four cases.

 * @param[in] block A block in the heap
 * @return the pointer pointing to the start of the coalesced block
 */

static block_t *coalesce_block(block_t *block) {
    dbg_requires(block != NULL);
    dbg_requires(!get_alloc(block));
    block_t *nxt_block = find_next(block);
    word_t nxt_alloc = get_alloc(nxt_block);
    block_t *pre_block = NULL;
    word_t pre_size = 0;

    word_t pre_alloc = (block->header & prev_alloc_mask) >> 1;
    word_t pre_mini = (block->header & mini_block_mask) >> 2;

    if (!pre_alloc) // if the previous block is free
    {
        if (pre_mini)
        // if the previous block is mini, then we can't use find_prev since mini
        // block doesn't have footer
        {
            pre_block = find_prev_mini(block);
            pre_size = get_size(pre_block);
        } else
        // The previous block a regular free block
        {
            pre_block = find_prev(block);
            pre_size = get_size(pre_block);
        }
    }

    word_t size = get_size(block);
    word_t nxt_size = get_size(nxt_block);

    block_t *res;

    if (pre_alloc && nxt_alloc) // Case 1: both prev and next are allocated
    {
        res = block;
    }

    else if (pre_alloc && (!nxt_alloc)) // Case 2: only prev is allocated
    {
        /*remove the nxt_block from free list*/
        remove_block(nxt_block);

        /*remove block from free list*/
        remove_block(block);

        /*combine the two blocks together*/
        size += nxt_size;
        write_block(block, size, false);

        /*add the newly created block to the front of free list*/
        insert(block);

        res = block;
    }

    else if ((!pre_alloc) && nxt_alloc) // Case 3: only next is allocated
    {
        /*remove the pre_block from free list*/
        remove_block(pre_block);

        /*remove block from free list*/
        remove_block(block);

        /*combine the two blocks together*/
        size += pre_size;
        write_block(pre_block, size, false);

        /*add the newly created block to the front of free list*/
        insert(pre_block);

        res = pre_block;
    }

    else // Case 4: both prev and next are allocated
    {
        /*remove the nxt_block from free list*/
        remove_block(nxt_block);
        /*remove the pre_block from free list*/
        remove_block(pre_block);

        /*remove block from free list*/
        remove_block(block);

        /*combine three blocks together*/
        size += (pre_size + nxt_size);
        write_block(pre_block, size, false);

        /*add the newly created block to the front of free list*/
        insert(pre_block);

        res = pre_block;
    }

    dbg_ensures(res != NULL);
    dbg_ensures(!get_alloc(res));
    dbg_ensures(mm_checkheap(__LINE__));
    return res;
}

/**
 * @brief when the heap size is not enough or allocation, we use extend_heap to
  enlarge the size of the heap.
 *
 * @param[in] size
 * @return pointer pointing the start of the free block after coalesce
 */
static block_t *extend_heap(size_t size) {
    // dbg_requires(size > 0);
    void *bp; // new payload

    // Allocate an even number of words to maintain alignment
    size = round_up(size, dsize);
    if ((bp = mem_sbrk((intptr_t)size)) == (void *)-1) {
        return NULL;
    }

    // Initialize free block header/footer
    block_t *block = payload_to_header(bp);
    write_block(block, size, false);

    // Create new epilogue header
    block_t *block_next = find_next(block);
    write_epilogue(block_next);

    // Coalesce in case the previous block was free

    /*Add the free block to the free list before call coalesce*/
    insert(block);

    block = coalesce_block(block);

    // dbg_ensures(!get_alloc(block));
    return block;
}

/**
 * @brief The function split free blocks into two smaller free blocks
 * if the free block is too large. We need split since this can lower the
 * internal fragmentation
 *
 * @param[in] block A block in the heap
 * @param[in] asize The size of the block we want to create
 */
static void split_block(block_t *block, size_t asize) {
    dbg_requires(get_alloc(block));
    /* TODO: Can you write a precondition about the value of asize? */

    // Remove the block from the free list
    remove_block(block);

    size_t block_size = get_size(block);

    if ((block_size - asize) >= mini_block_size) {
        /*To determine whether we can split the block by checking whether the
        difference is larger than a mini block size*/
        block_t *block_next;
        write_block(block, asize, true);

        block_next = find_next(block);
        write_block(block_next, block_size - asize, false);

        // insert the newly created free block into the free list
        insert(block_next);
    }

    dbg_ensures(get_alloc(block));
}

/**
 * @brief find_more is a helper of find_fit. After we find a usable free block,
 * we can search more elements from the list and try to find a smaller usable
 * free block to increase utilization
 * @param[in] bsize The usable free block size
 * @param[in] block A free block
 * @param[in] asize The block size we want
 * @return A smaller usable free block is we can find one, else NULL
 */
static block_t *find_more(size_t bsize, block_t *block, size_t asize) {
    block_t *res = NULL;
    size_t count = 0; // record the number of free blocks we have searched
    for (block_t *b = block; b != NULL && count < 5; b = b->next) {
        word_t cur_size = get_size(b);
        if (cur_size < bsize && asize <= cur_size) {
            bsize = cur_size;
            res = b;
        }
        count++;
    }
    return res;
}

/**
 * @brief find_fit finds a usable free block from the free list, we apply find
 * fit stratgy here
 *
 * @param[in] asize The block size we want
 * @return A usable free block
 */
static block_t *find_fit(size_t asize) {
    block_t *block;

    size_t idx = get_rootpos(asize); // find the specific free list

    for (size_t i = idx; i < 14; i++)
    /*since the current free list may not have free blocks with size larger than
     asize, we need to search larger size classes*/
    {
        for (block = root[i]; block != NULL; block = block->next) {
            if (asize <= get_size(block)) {
                block_t *tmp = find_more(get_size(block), block->next, asize);
                // try find smaller free blocks
                if (tmp != NULL)
                    block = tmp;
                return block;
            }
        }
    }

    return NULL; // no fit found
}

/**
 * @brief check whether heap is correct
 *
 * @param[in] line The specific line we want to check the heap
 * @return heap correctness
 */
bool mm_checkheap(int line) {
    /*check for prologue*/
    word_t prologue = *(word_t *)(mem_heap_lo());
    if (extract_size(prologue) != 0 && !extract_alloc(prologue))
        return false;

    /*check for epilogue*/
    word_t epilogue = *(word_t *)((char *)mem_heap_hi() - 7);
    if (extract_size(epilogue) != 0 && !extract_alloc(epilogue))
        return false;

    block_t *block;
    size_t s = 16;       // size of prologue plus epilogue
    size_t num_free = 0; // count the number of free blocks

    for (block = heap_start; get_size(block) > 0; block = find_next(block)) {
        size_t header_size = get_size(block);
        bool header_alloc = get_alloc(block);

        if (header_alloc == 0)
            num_free++; // count the number of free block on the heap

        bool mini = (header_size == mini_block_size);
        // check 16 bytes alignment
        if (header_size % 16 != 0 || header_size < mini_block_size)
            return false;

        if (!header_alloc & !mini)
        // check whether header size and footer size match
        {
            size_t footer_size = extract_size(*header_to_footer(block));
            if (header_size != footer_size)
                return false;
        }

        bool pre_alloc = get_prev_alloc(block);
        if (header_alloc == 0 && pre_alloc == 0)
            return false; // check continuous free blocks

        // check whether prev block match the information stored in the current
        // block
        block_t *nxt = find_next(block);
        if (get_prev_mini(nxt) != mini)
            return false;
        if (get_prev_alloc(nxt) != header_alloc)
            return false;

        s += header_size;
    }

    /*explicit list & seg list*/
    size_t test_free = 0; // num of free blocks in free lists

    size_t range_up = mini_block_size;   // mim size in each partition
    size_t range_down = mini_block_size; // max size in each partition

    for (size_t idx = 0; idx < 14; idx++) {
        range_down = range_up; // change min size in current partition
        range_up = mini_block_size << idx; // change max size in current
                                           // partition

        if (root[idx] == NULL)
            continue;

        else {
            for (block = root[idx]; block != NULL; block = block->next) {
                test_free++; // increase the count of free blocks

                if (get_alloc(block)) // check whether all blocks in free lists
                                      // are free
                    return false;

                if ((char *)mem_heap_lo() > (char *)block ||
                    (char *)mem_heap_hi() < (char *)block)
                    // check all free list pointers are between mem_heap_lo()
                    // and mem_heap_hi()
                    return false;

                size_t cur_block_size = get_size(block);
                if (cur_block_size < range_down)
                    // check whether the block belongs to correct partition
                    return false;

                if (idx != 13 && cur_block_size > range_up)
                    // check whether the block belongs to correct partition
                    return false;

                if (block->next == NULL)
                    continue;

                else {
                    if (block->next->prev != block)
                        // check all next/prev points are consistent
                        return false;
                }
            }
        }
    }

    if (test_free != num_free)
        return false; // check whether the number of free blocks match

    return (s ==
            mem_heapsize()); // check whether blocks lie within heap boundaries
}

/**
 * @brief Initialize a heap.
 *
 * @return whether the initial heap is created successfully
 */
bool mm_init(void) {
    // Create the initial empty heap
    word_t *start = (word_t *)(mem_sbrk(2 * wsize));

    if (start == (void *)-1) {
        return false;
    }

    /*
     * TODO: delete or replace this comment once you've thought about it.
     * Think about why we need a heap prologue and epilogue. Why do
     * they correspond to a block footer and header respectively?
     */

    start[0] = pack(0, true); // Heap prologue (block footer)
    start[1] = pack(0, true); // Heap epilogue (block header)
    start[1] |= prev_alloc_mask;

    // Heap starts with first "block header", currently the epilogue
    heap_start = (block_t *)&(start[1]);

    for (size_t i = 0; i < 14; i++) {
        root[i] = NULL;
    }

    // Extend the empty heap with a free block of chunksize bytes
    if (extend_heap(chunksize) == NULL) {
        return false;
    }

    return true;
}

/**
 * @brief allocates a specified amount of memory on the heap and returns a
 * pointer to it
 *
 * @param[in] size
 * @return
 */
void *malloc(size_t size) {
    dbg_requires(mm_checkheap(__LINE__));

    size_t asize;      // Adjusted block size
    size_t extendsize; // Amount to extend heap if no fit is found
    block_t *block;
    void *bp = NULL;

    // Initialize heap if it isn't initialized
    if (heap_start == NULL) {
        if (!(mm_init())) {
            dbg_printf("Problem initializing heap. Likely due to sbrk");
            return NULL;
        }
    }

    // Ignore spurious request
    if (size == 0) {
        dbg_ensures(mm_checkheap(__LINE__));
        return bp;
    }

    // Adjust block size to include overhead and to meet alignment requirements
    asize = round_up(size + wsize, dsize);

    // Search the free list for a fit
    block = find_fit(asize);

    // If no fit is found, request more memory, and then and place the block
    if (block == NULL) {
        // Always request at least chunksize
        extendsize = max(asize, chunksize);
        block = extend_heap(extendsize);
        // extend_heap returns an error
        if (block == NULL) {
            return bp;
        }
    }

    // The block should be marked as free
    dbg_assert(!get_alloc(block));

    // Mark block as allocated
    size_t block_size = get_size(block);
    write_block(block, block_size, true);

    // Try to split the block if too large
    split_block(block, asize);

    bp = header_to_payload(block);

    dbg_ensures(mm_checkheap(__LINE__));
    return bp;
}

/**
 * @brief free a block on the heap
 *
 * @param[in] bp A given payload
 */
void free(void *bp) {
    dbg_requires(mm_checkheap(__LINE__));

    if (bp == NULL) {
        return;
    }

    block_t *block = payload_to_header(bp);
    size_t size = get_size(block);

    // The block should be marked as allocated
    dbg_assert(get_alloc(block));

    // Mark the block as free
    write_block(block, size, false);

    // Try to coalesce the block with its neighbors

    /*Add the free block to the free list before call coalesce*/
    insert(block);

    coalesce_block(block);

    dbg_ensures(mm_checkheap(__LINE__));
}

/**
 * @brief resizes a previously allocated block of memory to a new size, possibly
 * moving it if needed
 *
 * @param[in] ptr
 * @param[in] size
 * @return
 */
void *realloc(void *ptr, size_t size) {
    block_t *block = payload_to_header(ptr);
    size_t copysize;
    void *newptr;

    // If size == 0, then free block and return NULL
    if (size == 0) {
        free(ptr);
        return NULL;
    }

    // If ptr is NULL, then equivalent to malloc
    if (ptr == NULL) {
        return malloc(size);
    }

    // Otherwise, proceed with reallocation
    newptr = malloc(size);

    // If malloc fails, the original block is left untouched
    if (newptr == NULL) {
        return NULL;
    }

    // Copy the old data
    copysize = get_payload_size(block); // gets size of old payload
    if (size < copysize) {
        copysize = size;
    }
    memcpy(newptr, ptr, copysize);

    // Free the old block
    free(ptr);

    return newptr;
}

/**
 * @brief allocates memory for an array of elements, initializes all bytes to
 * zero, and returns a pointer to the allocated memory
 *
 * @param[in] elements
 * @param[in] size
 * @return
 */
void *calloc(size_t elements, size_t size) {
    void *bp;
    size_t asize = elements * size;

    if (elements == 0) {
        return NULL;
    }
    if (asize / elements != size) {
        // Multiplication overflowed
        return NULL;
    }

    bp = malloc(asize);
    if (bp == NULL) {
        return NULL;
    }

    // Initialize all bits to 0
    memset(bp, 0, asize);

    return bp;
}

/*
 *****************************************************************************
 * Do not delete the following super-secret(tm) lines!                       *
 *                                                                           *
 * 53 6f 20 79 6f 75 27 72 65 20 74 72 79 69 6e 67 20 74 6f 20               *
 *                                                                           *
 * 66 69 67 75 72 65 20 6f 75 74 20 77 68 61 74 20 74 68 65 20               *
 * 68 65 78 61 64 65 63 69 6d 61 6c 20 64 69 67 69 74 73 20 64               *
 * 6f 2e 2e 2e 20 68 61 68 61 68 61 21 20 41 53 43 49 49 20 69               *
 *                                                                           *
 * 73 6e 27 74 20 74 68 65 20 72 69 67 68 74 20 65 6e 63 6f 64               *
 * 69 6e 67 21 20 4e 69 63 65 20 74 72 79 2c 20 74 68 6f 75 67               *
 * 68 21 20 2d 44 72 2e 20 45 76 69 6c 0a c5 7c fc 80 6e 57 0a               *
 *                                                                           *
 *****************************************************************************
 */
